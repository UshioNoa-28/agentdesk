"""Suspend / Resume 人机中断全链路测试：沙箱单阶段 run、图恢复、运行时状态机与真 SQLite。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.core.application.graph.agent_graph import AgentGraph
from agent.core.application.graph.state import AgentState
from agent.core.application.hooks import HookBus, MessagePersistenceHook
from agent.core.application.ports.model.tokenizer import TokenCounter
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.domain.hooks import (
    BeforeModelHookContext,
    BeforeToolHookContext,
    OnStopHookContext,
    TurnEndHookContext,
)
from agent.core.domain.interruption import (
    PermissionRequest,
    ResumeContext,
    SuspendedItem,
    Suspension,
    SuspensionStatus,
)
from agent.core.domain.messages import MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ToolCall
from agent.core.domain.multi_agent import (
    MAIN_AGENT_NAME,
    AgentMessage,
    AgentStatus,
    Answered,
    Queued,
    Suspended,
)
from agent.core.domain.streaming import RunSuspended
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ok_result,
)
from agent.core.infrastructure.db import (
    SqlAlchemyUnitOfWorkRunner,
    build_database_engine,
    initialize_database,
)
from agent.core.infrastructure.metatools import MetaToolRegistry
from agent.core.infrastructure.metatools.interaction.ask_user import AskUserTool
from agent.core.infrastructure.metatools.shell.bash import BashTool
from agent.core.infrastructure.metatools.workspace.edit_file import EditFileTool
from agent.core.infrastructure.metatools.workspace.file_guard import WorkspaceFileGuard
from agent.core.infrastructure.metatools.workspace.read_file import ReadFileTool
from agent.core.infrastructure.runtime import AgentRuntimeManager, AsyncMessageBus
from agent.core.infrastructure.runtime.stream_hub import StreamHub
from agent.core.infrastructure.settings import DatabaseSettings
from agent.exceptions import ConflictError, SuspensionExpiredError
from agent.modules.context.application.projector import MessageContextProjector
from agent.modules.context.domain.settings import ContextSettings
from agent.modules.mcp.infrastructure.tools.execute_mcp import ExecuteMcpTool
from agent.modules.sandbox import BubblewrapSandbox, SandboxConfig, SandboxMode


class _SimpleTokenCounter(TokenCounter):
    def count_text(self, content: str) -> int:
        return max(1, len(content) // 4) if content else 0

    def truncate_text(self, content: str, max_tokens: int, *, marker: str) -> str:
        limit = max_tokens * 4
        if len(content) <= limit:
            return content
        return content[: max(0, limit - len(marker))] + marker


class _InspectBashTool(AgentTool):
    def __init__(self) -> None:
        self.invocations: list[tuple[str, ...]] = []
        self._definition = BashTool().definition

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
        cmd = str(arguments["command"])
        assert context.spawner is not None
        captured: list[tuple[str, ...]] = []

        async def _fake_exec(*argv: str, **kwargs: object) -> object:
            del kwargs
            captured.append(tuple(argv))
            return object()

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
            await context.spawner(cmd)
        self.invocations.append(captured[0])
        return ok_result({"exit_code": 0, "argv": list(captured[0])})


class _FakeMcpTool(AgentTool):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self._definition = ToolMetadata(
            name="execute_mcp",
            description="fake mcp",
            parameters={
                "type": "object",
                "properties": {
                    "mcp": {"type": "string", "pattern": r"\S"},
                    "tool": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["mcp"],
            },
        )

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
        self.calls.append((context.caller_session_id, str(arguments["mcp"])))
        return ok_result({"mcp": arguments["mcp"]})


class _ScriptedModel:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.seen_messages: list[list[ModelMessage]] = []

    async def ainvoke(self, *, messages, tools=(), tool_choice=None, max_output_tokens=None):
        del tools, tool_choice, max_output_tokens
        self.seen_messages.append(list(messages))
        return self._turns.pop(0)


class SandboxSuspendAndRunTests(IsolatedAsyncioTestCase):
    async def test_run_suspend_and_resume_resolution_for_bash_edit_and_mcp(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ext = root / "ext"
            ws.mkdir()
            ext.mkdir()
            ext_file = ext / "notes.txt"
            ext_file.write_text("first", encoding="utf-8")

            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                home=root,
                bwrap_bin="/usr/bin/bwrap",
            )
            bash_tool = _InspectBashTool()
            guard = WorkspaceFileGuard()
            await ReadFileTool(file_guard=guard).aexecute(
                {"path": ext_file.as_posix()},
                context=ToolContext(caller_session_id="s1"),
            )
            edit_tool = EditFileTool(file_guard=guard)
            mcp_tool = _FakeMcpTool()

            # 1) expanded bash: run 挂起 -> allow_always 落盘 -> 二次 run 直接放行
            exp_call = ToolCall(
                id="c-exp",
                name="bash",
                arguments={
                    "command": "uv sync",
                    "sandbox": "expanded",
                    "allow_network": True,
                    "justification": "download deps",
                },
            )
            item = await sandbox.run(session_id="s1", call=exp_call, tool=bash_tool)
            self.assertIsInstance(item, SuspendedItem)
            assert isinstance(item, SuspendedItem)
            assert isinstance(item.request, PermissionRequest)
            self.assertTrue(item.request.allow_always)
            self.assertEqual("expanded", item.request.arguments.get("sandbox"))

            res = await sandbox.run(
                session_id="s1",
                call=exp_call,
                tool=bash_tool,
                resolution={"decision": "allow_always"},
            )
            assert isinstance(res, ToolResult)
            self.assertTrue(json.loads(res.content)["ok"])
            self.assertNotIn("--unshare-net", bash_tool.invocations[-1])
            second_exp = await sandbox.run(session_id="s1", call=exp_call, tool=bash_tool)
            assert isinstance(second_exp, ToolResult)
            self.assertTrue(json.loads(second_exp.content)["ok"])

            # 2) unsandboxed -> allow_always=False，reject 拒绝，allow 直跑宿主机 bash
            esc_call = ToolCall(
                id="c-esc",
                name="bash",
                arguments={
                    "command": "docker ps",
                    "sandbox": "unsandboxed",
                    "justification": "host daemon",
                },
            )
            item_esc = await sandbox.run(session_id="s1", call=esc_call, tool=bash_tool)
            assert isinstance(item_esc, SuspendedItem)
            assert isinstance(item_esc.request, PermissionRequest)
            self.assertFalse(item_esc.request.allow_always)

            rej = await sandbox.run(
                session_id="s1",
                call=esc_call,
                tool=bash_tool,
                resolution={"decision": "reject"},
            )
            assert isinstance(rej, ToolResult)
            self.assertEqual("permission_reject", json.loads(rej.content)["error"]["code"])

            ok_esc = await sandbox.run(
                session_id="s1",
                call=esc_call,
                tool=bash_tool,
                resolution={"decision": "allow"},
            )
            assert isinstance(ok_esc, ToolResult)
            self.assertTrue(json.loads(ok_esc.content)["ok"])
            self.assertEqual(("bash", "-c", "docker ps"), bash_tool.invocations[-1])

            # 3) 越界 edit_file -> allow_always 落盘后二次免批
            edit_call = ToolCall(
                id="c-edit",
                name="edit_file",
                arguments={
                    "path": ext_file.as_posix(),
                    "old_text": "first",
                    "new_text": "second",
                },
            )
            item_edit = await sandbox.run(session_id="s1", call=edit_call, tool=edit_tool)
            assert isinstance(item_edit, SuspendedItem)

            edit_res = await sandbox.run(
                session_id="s1",
                call=edit_call,
                tool=edit_tool,
                resolution={"decision": "allow_always"},
            )
            assert isinstance(edit_res, ToolResult)
            self.assertTrue(json.loads(edit_res.content)["ok"])
            self.assertEqual("second", ext_file.read_text(encoding="utf-8"))
            edit_call_2 = ToolCall(
                id="c-edit-2",
                name="edit_file",
                arguments={
                    "path": ext_file.as_posix(),
                    "old_text": "second",
                    "new_text": "third",
                },
            )
            edit_res_2 = await sandbox.run(session_id="s1", call=edit_call_2, tool=edit_tool)
            assert isinstance(edit_res_2, ToolResult)
            self.assertTrue(json.loads(edit_res_2.content)["ok"])
            self.assertEqual("third", ext_file.read_text(encoding="utf-8"))

            # 4) 未授权 execute_mcp（子代理审批路由到 main-1）-> allow_always 后免批
            mcp_call = ToolCall(id="c-mcp", name="execute_mcp", arguments={"mcp": "github"})
            item_mcp = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                is_subagent=True,
                call=mcp_call,
                tool=mcp_tool,
            )
            assert isinstance(item_mcp, SuspendedItem)
            assert isinstance(item_mcp.request, PermissionRequest)
            self.assertEqual("main-1", item_mcp.request.session_id)

            mcp_res = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                is_subagent=True,
                call=mcp_call,
                tool=mcp_tool,
                resolution={"decision": "allow_always"},
            )
            assert isinstance(mcp_res, ToolResult)
            self.assertTrue(json.loads(mcp_res.content)["ok"])
            self.assertEqual([("sub-1", "github")], mcp_tool.calls)
            mcp_res_2 = await sandbox.run(session_id="sub-1", call=mcp_call, tool=mcp_tool)
            assert isinstance(mcp_res_2, ToolResult)
            self.assertTrue(json.loads(mcp_res_2.content)["ok"])

    async def test_subagent_redlines_fail_directly_without_suspending(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            sandbox = BubblewrapSandbox(workspace_root=ws, home=root, bwrap_bin="/usr/bin/bwrap")
            call = ToolCall(
                id="c1",
                name="bash",
                arguments={"command": "id", "sandbox": "unsandboxed", "justification": "escape"},
            )
            tool = _InspectBashTool()
            res = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                is_subagent=True,
                call=call,
                tool=tool,
            )
            assert isinstance(res, ToolResult)
            self.assertEqual("sandbox_denied", json.loads(res.content)["error"]["code"])


class GraphToolSuspendResumeTests(IsolatedAsyncioTestCase):
    async def test_mixed_batch_executes_safe_tools_suspends_rest_and_resumes(
        self,
    ) -> None:
        """同批 [read_file, edit_file(越界), ask_user]：安全工具先落结果，挂起项不重跑安全工具。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ext = root / "ext"
            ws.mkdir()
            ext.mkdir()
            (ws / "in.txt").write_text("hello", encoding="utf-8")
            ext_file = ext / "out.txt"
            ext_file.write_text("before", encoding="utf-8")

            guard = WorkspaceFileGuard()
            read_tool = ReadFileTool(file_guard=guard)
            await read_tool.aexecute(
                {"path": ext_file.as_posix()},
                context=ToolContext(caller_session_id="s1"),
            )

            read_exec_count = 0

            class _CountingReadTool(AgentTool):
                @property
                def definition(self) -> ToolMetadata:
                    return read_tool.definition

                async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
                    nonlocal read_exec_count
                    read_exec_count += 1
                    return await read_tool.aexecute(arguments, context=context)

            on_stop_called = 0
            turn_end_called = 0
            bus = HookBus()

            async def _on_stop(_ctx: OnStopHookContext) -> None:
                nonlocal on_stop_called
                on_stop_called += 1

            async def _turn_end(_ctx: TurnEndHookContext) -> None:
                nonlocal turn_end_called
                turn_end_called += 1

            bus.on_stop(_on_stop)
            bus.turn_end(_turn_end)

            c1 = ToolCall(id="c1", name="read_file", arguments={"path": (ws / "in.txt").as_posix()})
            c2 = ToolCall(
                id="c2",
                name="edit_file",
                arguments={"path": ext_file.as_posix(), "old_text": "before", "new_text": "after"},
            )
            c3 = ToolCall(
                id="c3",
                name="ask_user",
                arguments={"question": "Continue?", "options": ["yes", "no"]},
            )
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c1, c2, c3)),
                        tool_calls=(c1, c2, c3),
                    ),
                    ModelTurn(message=ModelMessage.assistant(content="all good"), tool_calls=()),
                ]
            )
            sandbox = BubblewrapSandbox(workspace_root=ws, home=root)
            graph = AgentGraph(max_turns=4, model=model, tool_runner=sandbox, hook_bus=bus)
            tools = (_CountingReadTool(), EditFileTool(file_guard=guard), AskUserTool())

            first = await graph.ainvoke(
                messages=[ModelMessage.human("go")],
                tools=tools,
                caller_session_id="s1",
            )

            self.assertEqual("suspended", first["status"])
            pending_items = first["pending_items"]
            self.assertEqual(1, read_exec_count)
            self.assertEqual(0, on_stop_called)
            self.assertEqual(0, turn_end_called)
            self.assertEqual("before", ext_file.read_text(encoding="utf-8"))
            self.assertEqual(["c2", "c3"], [item.tool_call_id for item in pending_items])
            first_tool_ids = [m.tool_call_id for m in first["messages"] if m.role == "tool"]
            self.assertEqual(["c1"], first_tool_ids)

            sus = Suspension(
                id="sus-1",
                session_id="s1",
                notify_session_id="s1",
                status=SuspensionStatus.SUSPENDED,
                anchor_seq=1,
                turns=int(first["turns"]),
                scratch=dict(first["scratch"]),
                sent_to_main=bool(first["sent_to_main"]),
                pending_items=tuple(pending_items),
            )
            resolutions = sus.build_resolutions(
                {"c2": {"decision": "allow"}, "c3": {"answer": "yes"}}
            )
            resumed = await graph.ainvoke(
                messages=list(first["messages"]),
                tools=tools,
                caller_session_id="s1",
                resume_context=ResumeContext(suspension=sus, resolutions=resolutions),
            )

            self.assertEqual("completed", resumed["status"])
            # c1 不会在 resume 时重复执行。
            self.assertEqual(1, read_exec_count)
            self.assertEqual(1, on_stop_called)
            self.assertEqual(1, turn_end_called)
            self.assertEqual("after", ext_file.read_text(encoding="utf-8"))
            tool_ids = [m.tool_call_id for m in model.seen_messages[-1] if m.role == "tool"]
            self.assertEqual(["c1", "c2", "c3"], tool_ids)

    async def test_before_tool_hook_can_block_or_rewrite_before_execution(self) -> None:
        """before_tool Hook 先于 execute_tools：拦截后不挂起，改参入工作区后免审批。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ext = root / "ext"
            ws.mkdir()
            ext.mkdir()
            ws_file = ws / "ok.txt"
            ws_file.write_text("old", encoding="utf-8")

            guard = WorkspaceFileGuard()
            await ReadFileTool(file_guard=guard).aexecute(
                {"path": ws_file.as_posix()},
                context=ToolContext(caller_session_id="s1"),
            )

            bus = HookBus()

            async def _hook(ctx: BeforeToolHookContext) -> None:
                if ctx.call.id == "c-block":
                    ctx.blocked = True
                    ctx.block_reason = "hook denied"
                elif ctx.call.id == "c-rewrite":
                    ctx.call = ToolCall(
                        id=ctx.call.id,
                        name=ctx.call.name,
                        arguments={**ctx.call.arguments, "path": ws_file.as_posix()},
                    )

            bus.before_tool(_hook)

            c_block = ToolCall(
                id="c-block",
                name="edit_file",
                arguments={"path": (ext / "x.txt").as_posix(), "old_text": "a", "new_text": "b"},
            )
            c_rewrite = ToolCall(
                id="c-rewrite",
                name="edit_file",
                arguments={
                    "path": (ext / "y.txt").as_posix(),
                    "old_text": "old",
                    "new_text": "new",
                },
            )
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_block, c_rewrite)),
                        tool_calls=(c_block, c_rewrite),
                    ),
                    ModelTurn(message=ModelMessage.assistant(content="done"), tool_calls=()),
                ]
            )
            sandbox = BubblewrapSandbox(workspace_root=ws, home=root)
            graph = AgentGraph(max_turns=3, model=model, tool_runner=sandbox, hook_bus=bus)

            res = await graph.ainvoke(
                messages=[ModelMessage.human("go")],
                tools=(EditFileTool(file_guard=guard),),
                caller_session_id="s1",
            )
            self.assertEqual("completed", res["status"])
            self.assertEqual("new", ws_file.read_text(encoding="utf-8"))

    async def test_graph_intercepts_invalid_arguments_before_tool_runner(self) -> None:
        runner = AsyncMock()
        graph = AgentGraph(max_turns=4, model=AsyncMock(), tool_runner=runner)

        for tool, call in (
            (
                ReadFileTool(),
                ToolCall(id="c1", name="read_file", arguments={"path": "../secret"}),
            ),
            (
                EditFileTool(),
                ToolCall(
                    id="c2",
                    name="edit_file",
                    arguments={"path": "docs/a.md", "old_text": "a", "new_text": "b"},
                ),
            ),
            (
                ExecuteMcpTool(MagicMock()),
                ToolCall(
                    id="c3",
                    name="execute_mcp",
                    arguments={"mcp": "   ", "tool": "x", "arguments": {}},
                ),
            ),
        ):
            with self.subTest(tool=tool.definition.name):
                result = json.loads(
                    (
                        await graph._execute_tool(
                            AgentState(tools=[tool], caller_session_id="session-1"),
                            call,
                        )
                    ).content
                )
                self.assertEqual("invalid_tool_arguments", result["error"]["code"])
        runner.run.assert_not_awaited()


class RuntimeSuspendResumeIntegrationTests(IsolatedAsyncioTestCase):
    """端到端：真实 SQLite + MessageContextProjector + AgentGraph + RoutedAgent + Manager。"""

    def _build_stack(
        self,
        *,
        db_url: str,
        workspace: Path,
        home: Path,
        model: _ScriptedModel,
        extra_tools: tuple[AgentTool, ...] = (),
        sandbox_mode: SandboxMode = SandboxMode.DEFAULT,
    ):
        engine = build_database_engine(DatabaseSettings(database_url=db_url))
        factory = async_sessionmaker(engine, expire_on_commit=False)
        uow_runner = SqlAlchemyUnitOfWorkRunner(factory)
        sessions = SessionService(uow_runner=uow_runner)
        messages = MessageService(uow_runner=uow_runner, session_service=sessions)
        projector = MessageContextProjector(
            token_counter=TokenCounterService(_SimpleTokenCounter()),
            settings=ContextSettings(),
        )
        bus = HookBus()
        MessagePersistenceHook(messages).register(bus)

        async def _prepare_context(ctx: BeforeModelHookContext) -> None:
            history = await sessions.history(ctx.session_id)
            ctx.messages = projector.project(history)

        bus.before_model(_prepare_context, priority=10)

        guard = WorkspaceFileGuard()
        sandbox = BubblewrapSandbox(
            workspace_root=workspace,
            config=SandboxConfig(mode=sandbox_mode),
            home=home,
            bwrap_bin="/usr/bin/bwrap",
        )
        graph = AgentGraph(max_turns=6, model=model, tool_runner=sandbox, hook_bus=bus)
        all_tools: list[AgentTool] = [
            ReadFileTool(file_guard=guard),
            EditFileTool(file_guard=guard),
            AskUserTool(),
            *extra_tools,
        ]
        meta_tools = MetaToolRegistry(all_tools)
        hub = StreamHub()
        msg_bus = AsyncMessageBus()
        manager = AgentRuntimeManager(
            session_service=sessions,
            message_service=messages,
            graph=graph,
            meta_tools=meta_tools,
            bus=msg_bus,
            stream_hub=hub,
        )
        service = AgentService(runtime=manager)
        return {
            "engine": engine,
            "uow_runner": uow_runner,
            "sessions": sessions,
            "messages": messages,
            "hub": hub,
            "bus": msg_bus,
            "manager": manager,
            "service": service,
        }

    async def test_suspend_resume_concurrent_cas_and_subagent_silent_inbound(self) -> None:
        """主控挂起→子代理静默入库不唤醒→并发双 resume 仅执行一次→模型同时见两者。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            db_url = f"sqlite+aiosqlite:///{root / 'agentdesk.db'}"

            mcp_tool = _FakeMcpTool()
            c_mcp = ToolCall(id="c-mcp", name="execute_mcp", arguments={"mcp": "github"})
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_mcp,)),
                        tool_calls=(c_mcp,),
                    ),
                    ModelTurn(message=ModelMessage.assistant(content="all set"), tool_calls=()),
                ]
            )
            stack = self._build_stack(
                db_url=db_url,
                workspace=ws,
                home=root,
                model=model,
                extra_tools=(mcp_tool,),
            )
            await initialize_database(stack["engine"])
            try:
                session = await stack["sessions"].create(
                    title="main",
                    allowed_tools=("execute_mcp", "ask_user", "read_file", "edit_file"),
                )
                events: list[object] = []
                stack["hub"].subscribe(session.id, lambda ev: events.append(ev.payload))

                outcome = await stack["service"].ask(
                    session_id=session.id,
                    question="list issues",
                    sender="user",
                )
                self.assertIsInstance(outcome, Suspended)
                assert isinstance(outcome, Suspended)
                self.assertEqual(
                    AgentStatus.SUSPENDED,
                    stack["bus"].get_status(session.id),
                )
                self.assertTrue(any(isinstance(ev, RunSuspended) for ev in events))
                self.assertEqual(0, len(mcp_tool.calls))

                # 挂起期间子代理发来异步汇报：静默入库，不唤醒主控，状态保持 SUSPENDED。
                await stack["bus"].dispatch(
                    AgentMessage(
                        content="Subagent finished indexing.",
                        sender="coder",
                        recipient=MAIN_AGENT_NAME,
                        session_id=session.id,
                    )
                )
                await stack["bus"].stop()
                self.assertEqual(1, len(model.seen_messages))
                self.assertEqual(
                    AgentStatus.SUSPENDED,
                    stack["bus"].get_status(session.id),
                )

                # 并发调用两次 resume：只有一次真正执行工具，另一次抛 SuspensionExpiredError。
                results = await asyncio.gather(
                    stack["service"].resume(
                        suspend_id=outcome.suspend_id,
                        responses={"c-mcp": {"decision": "allow"}},
                    ),
                    stack["service"].resume(
                        suspend_id=outcome.suspend_id,
                        responses={"c-mcp": {"decision": "allow"}},
                    ),
                    return_exceptions=True,
                )
                answered = [r for r in results if isinstance(r, Answered)]
                expired = [r for r in results if isinstance(r, SuspensionExpiredError)]
                self.assertEqual(1, len(answered))
                self.assertEqual(1, len(expired))
                self.assertEqual("all set", answered[0].message.content)
                self.assertEqual(1, len(mcp_tool.calls))
                self.assertEqual(AgentStatus.IDLE, stack["bus"].get_status(session.id))

                second_turn_msgs = model.seen_messages[1]
                tool_idx = next(i for i, m in enumerate(second_turn_msgs) if m.role == "tool")
                sub_idx = next(
                    i
                    for i, m in enumerate(second_turn_msgs)
                    if m.role == "human" and "Subagent finished indexing." in m.content
                )
                self.assertLess(tool_idx, sub_idx)
            finally:
                await stack["manager"].stop()
                await stack["engine"].dispose()

    async def test_suspended_rejects_user_ask_and_watermark_rejects_out_of_band_message(
        self,
    ) -> None:
        """挂起期间拒绝新用户 ask（不污染消息表）；cancel 后可新问；带外 user 消息触发水位拒绝。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            db_url = f"sqlite+aiosqlite:///{root / 'agentdesk.db'}"

            c_ask = ToolCall(
                id="c-ask",
                name="ask_user",
                arguments={"question": "A or B?", "options": ["A", "B"]},
            )
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_ask,)),
                        tool_calls=(c_ask,),
                    ),
                    ModelTurn(message=ModelMessage.assistant(content="moved on"), tool_calls=()),
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_ask,)),
                        tool_calls=(c_ask,),
                    ),
                ]
            )
            stack = self._build_stack(db_url=db_url, workspace=ws, home=root, model=model)
            await initialize_database(stack["engine"])
            try:
                session = await stack["sessions"].create(
                    title="stale",
                    allowed_tools=("ask_user",),
                )
                first = await stack["service"].ask(
                    session_id=session.id, question="q1", sender="user"
                )
                assert isinstance(first, Suspended)
                history_len_before = len(await stack["sessions"].history(session.id))

                # 挂起期间用户发新 ask 直接被拒绝，且不会写入消息表，原挂起依然活跃。
                with self.assertRaises(ConflictError):
                    await stack["service"].ask(
                        session_id=session.id, question="never mind, do X", sender="user"
                    )
                self.assertEqual(
                    history_len_before, len(await stack["sessions"].history(session.id))
                )
                self.assertEqual(
                    1, len(await stack["service"].list_suspensions(session_id=session.id))
                )

                # 用户显式 cancel 后作废旧挂起并归位 IDLE，再发新 ask 由 projector 补 synthetic。
                await stack["service"].cancel(session_id=session.id, sender="user")
                await stack["manager"].stop()
                self.assertEqual(
                    [], await stack["service"].list_suspensions(session_id=session.id)
                )
                second = await stack["service"].ask(
                    session_id=session.id, question="never mind, do X", sender="user"
                )
                assert isinstance(second, Answered)
                self.assertEqual("moved on", second.message.content)
                with self.assertRaises(SuspensionExpiredError) as caught_first:
                    await stack["service"].resume(
                        suspend_id=first.suspend_id,
                        responses={"c-ask": {"answer": "A"}},
                    )
                self.assertEqual("already_consumed", caught_first.exception.details["reason"])

                # 再次挂起后带外写入普通 user 消息，水位校验拒绝 resume。
                third = await stack["service"].ask(
                    session_id=session.id, question="q2", sender="user"
                )
                assert isinstance(third, Suspended)
                await stack["messages"].add(
                    session_id=session.id,
                    message=ModelMessage.human("out-of-band user message"),
                    metadata={"kind": MessageKind.USER, "source": "user"},
                )
                with self.assertRaises(SuspensionExpiredError) as caught:
                    await stack["service"].resume(
                        suspend_id=third.suspend_id,
                        responses={"c-ask": {"answer": "B"}},
                    )
                self.assertEqual("session_advanced", caught.exception.details["reason"])
            finally:
                await stack["manager"].stop()
                await stack["engine"].dispose()

    async def test_subagent_suspend_notifies_main_resumes_async_and_cascade_cancels(self) -> None:
        """子代理挂起→主会话可见→resume 后台恢复并回报；cancel 级联清子挂起。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            db_url = f"sqlite+aiosqlite:///{root / 'agentdesk.db'}"

            mcp_tool = _FakeMcpTool()
            c_mcp = ToolCall(id="c-sub-mcp", name="execute_mcp", arguments={"mcp": "github"})
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_mcp,)),
                        tool_calls=(c_mcp,),
                    ),
                    ModelTurn(
                        message=ModelMessage.assistant(content="subagent done"),
                        tool_calls=(),
                    ),
                    ModelTurn(
                        message=ModelMessage.assistant(content="main acknowledged"),
                        tool_calls=(),
                    ),
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_mcp,)),
                        tool_calls=(c_mcp,),
                    ),
                ]
            )
            stack = self._build_stack(
                db_url=db_url,
                workspace=ws,
                home=root,
                model=model,
                extra_tools=(mcp_tool,),
            )
            await initialize_database(stack["engine"])
            try:
                main = await stack["sessions"].create(
                    title="main-sub",
                    allowed_tools=("execute_mcp",),
                )
                sub = await stack["sessions"].create(
                    title=f"{main.id}_subagent_coder",
                    main_session_id=main.id,
                    allowed_tools=("execute_mcp",),
                )
                main_events: list[object] = []
                stack["hub"].subscribe(main.id, lambda ev: main_events.append(ev.payload))

                await stack["bus"].dispatch(
                    AgentMessage(
                        content="fetch github",
                        sender=MAIN_AGENT_NAME,
                        recipient="coder",
                        session_id=main.id,
                    )
                )
                await stack["bus"].stop()

                self.assertEqual(AgentStatus.SUSPENDED, stack["bus"].get_status(sub.id))
                pending = await stack["service"].list_suspensions(session_id=main.id)
                self.assertEqual(1, len(pending))
                self.assertEqual(sub.id, pending[0].session_id)
                self.assertTrue(any(isinstance(ev, RunSuspended) for ev in main_events))

                res = await stack["service"].resume(
                    suspend_id=pending[0].id,
                    responses={"c-sub-mcp": {"decision": "allow"}},
                )
                self.assertIsInstance(res, Queued)
                self.assertEqual(sub.id, res.session_id)
                await stack["bus"].stop()

                self.assertEqual([(sub.id, "github")], mcp_tool.calls)
                self.assertEqual(AgentStatus.IDLE, stack["bus"].get_status(sub.id))
                main_history = await stack["sessions"].history(main.id)
                self.assertTrue(
                    any(
                        "main acknowledged" in m.content
                        for m in main_history
                        if m.role == "assistant"
                    )
                )

                # 再次挂起后 cancel 主控 -> 级联取消子代理挂起记录。
                await stack["bus"].dispatch(
                    AgentMessage(
                        content="fetch again",
                        sender=MAIN_AGENT_NAME,
                        recipient="coder",
                        session_id=main.id,
                    )
                )
                await stack["bus"].stop()
                pending_again = await stack["service"].list_suspensions(session_id=main.id)
                self.assertEqual(1, len(pending_again))

                await stack["service"].cancel(session_id=main.id, sender="user")
                await stack["bus"].stop()
                self.assertEqual([], await stack["service"].list_suspensions(session_id=main.id))
                self.assertEqual(AgentStatus.IDLE, stack["bus"].get_status(sub.id))
            finally:
                await stack["manager"].stop()
                await stack["engine"].dispose()
