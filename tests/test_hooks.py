from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from dishka import make_async_container

from agent.container import providers
from agent.core.application.graph.agent_graph import AgentGraph, AgentGraphExecutionError
from agent.core.application.hooks import (
    HookBus,
    HookContributor,
)
from agent.core.domain.entities import Session
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    BeforeModelHookContext,
    BeforeToolHookContext,
    HookStage,
    OnStopHookContext,
    TurnEndHookContext,
)
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ToolCall
from agent.core.domain.tools import AgentTool, ToolMetadata, ToolResult
from agent.core.infrastructure.settings import StartupConfig
from agent.modules.context.application.hooks import ContextPreparationHook
from agent.modules.hooks.infrastructure import (
    HookConfigEntry,
    HookExecutionError,
    SubprocessHookContributor,
    SubprocessHookRunner,
    load_hook_configs,
)
from agent.modules.mcp.domain.models import McpMetadata
from agent.modules.memory.application.hooks import MemoryConsolidationHook
from agent.modules.skills.domain.models import SkillMetadata
from tests.tool_runner_support import DirectTestToolRunner


class HookBusTests(IsolatedAsyncioTestCase):
    async def test_runs_by_priority_then_registration_order(self) -> None:
        bus = HookBus()
        trace: list[str] = []

        async def external_script(ctx: BeforeModelHookContext) -> None:
            trace.append("script:100")
            ctx.append_system_fragments.append("extra")

        async def builtin_first(ctx: BeforeModelHookContext) -> None:
            trace.append("builtin:10:a")
            ctx.messages.append(ModelMessage.human("prepared"))

        async def builtin_second(ctx: BeforeModelHookContext) -> None:
            trace.append("builtin:10:b")

        bus.before_model(external_script, priority=100)
        bus.before_model(builtin_first, priority=10)
        bus.before_model(builtin_second, priority=10)

        ctx = BeforeModelHookContext(
            session_id="s1",
            messages=[],
            tools=(),
            turns=0,
            scratch={},
        )
        await bus.run(HookStage.BEFORE_MODEL, ctx)

        self.assertEqual(["builtin:10:a", "builtin:10:b", "script:100"], trace)
        self.assertEqual(["prepared"], [m.content for m in ctx.messages])
        self.assertEqual(["extra"], ctx.append_system_fragments)

    async def test_stop_propagation_halts_downstream_hooks(self) -> None:
        bus = HookBus()
        called: list[str] = []

        async def guard(ctx: BeforeToolHookContext) -> None:
            called.append("guard")
            ctx.block("blocked by policy")

        async def logger_hook(ctx: BeforeToolHookContext) -> None:
            called.append("logger")

        bus.before_tool(guard, priority=20)
        bus.before_tool(logger_hook, priority=100)

        ctx = BeforeToolHookContext(
            session_id="s1",
            call=ToolCall(id="c1", name="bash", arguments={"command": "rm -rf /"}),
            turns=1,
            scratch={},
        )
        await bus.run(HookStage.BEFORE_TOOL, ctx)

        self.assertEqual(["guard"], called)
        self.assertTrue(ctx.blocked)
        self.assertEqual("blocked by policy", ctx.block_reason)
        self.assertTrue(ctx.stop_propagation)

    async def test_all_six_stages_and_scratch_sharing(self) -> None:
        bus = HookBus()
        scratch: dict[str, object] = {}

        async def on_before_model(ctx: BeforeModelHookContext) -> None:
            ctx.scratch["step"] = "before_model"

        async def on_after_model(ctx: AfterModelHookContext) -> None:
            ctx.pending_tool_calls.append(ToolCall(id="c2", name="read_file", arguments={}))

        async def on_before_tool(ctx: BeforeToolHookContext) -> None:
            ctx.scratch["tool_seen"] = ctx.call.name

        async def on_after_tool(ctx: AfterToolHookContext) -> None:
            ctx.result = ToolResult(content="redacted")

        async def on_stop_hook(ctx: OnStopHookContext) -> None:
            ctx.request_continue("please verify tests")

        async def on_turn_end(ctx: TurnEndHookContext) -> None:
            ctx.scratch["done_seq"] = ctx.final_message.seq

        bus.before_model(on_before_model)
        bus.after_model(on_after_model)
        bus.before_tool(on_before_tool)
        bus.after_tool(on_after_tool)
        bus.on_stop(on_stop_hook)
        bus.turn_end(on_turn_end)

        await bus.run(
            HookStage.BEFORE_MODEL,
            BeforeModelHookContext(
                session_id="s1", messages=[], tools=(), turns=0, scratch=scratch
            ),
        )
        after_model_ctx = await bus.run(
            HookStage.AFTER_MODEL,
            AfterModelHookContext(
                session_id="s1",
                messages=[],
                assistant_message=ModelMessage.assistant(content="hi"),
                pending_tool_calls=[],
                turns=1,
                scratch=scratch,
            ),
        )
        before_tool_ctx = await bus.run(
            HookStage.BEFORE_TOOL,
            BeforeToolHookContext(
                session_id="s1",
                call=ToolCall(id="c1", name="bash", arguments={}),
                turns=1,
                scratch=scratch,
            ),
        )
        after_tool_ctx = await bus.run(
            HookStage.AFTER_TOOL,
            AfterToolHookContext(
                session_id="s1",
                call=ToolCall(id="c1", name="bash", arguments={}),
                result=ToolResult(content="secret"),
                turns=1,
                scratch=scratch,
            ),
        )
        on_stop_ctx = await bus.run(
            HookStage.ON_STOP,
            OnStopHookContext(
                session_id="s1",
                messages=[],
                assistant_message=ModelMessage.assistant(content="done"),
                turns=1,
                scratch=scratch,
            ),
        )
        await bus.run(
            HookStage.TURN_END,
            TurnEndHookContext(
                session_id="s1",
                final_message=Message(
                    id="m1",
                    session_id="s1",
                    seq=7,
                    role="assistant",
                    content="done",
                    metadata={"kind": MessageKind.ASSISTANT_ANSWER},
                    created_at=datetime.now(timezone.utc),
                ),
                turns=1,
                scratch=scratch,
            ),
        )

        self.assertEqual("before_model", scratch["step"])
        self.assertEqual(1, len(after_model_ctx.pending_tool_calls))
        self.assertFalse(before_tool_ctx.blocked)
        self.assertEqual("bash", scratch["tool_seen"])
        self.assertEqual("redacted", after_tool_ctx.result.content)
        self.assertEqual("please verify tests", on_stop_ctx.continue_prompt)
        self.assertEqual(7, scratch["done_seq"])

    async def test_before_model_exposes_skills_and_mcps_and_before_tool_supports_block(
        self,
    ) -> None:
        bus = HookBus()

        async def inspect_env(ctx: BeforeModelHookContext) -> None:
            names = [s.name for s in ctx.skills]
            servers = [mcp.name for mcp in ctx.mcps]
            ctx.append_system_fragments.append(f"skills={names} mcps={servers}")

        async def block_rm(ctx: BeforeToolHookContext) -> None:
            ctx.block("dangerous command")

        bus.before_model(inspect_env)
        bus.before_tool(block_rm)

        model_ctx = await bus.run(
            HookStage.BEFORE_MODEL,
            BeforeModelHookContext(
                session_id="s1",
                messages=[],
                tools=(),
                turns=0,
                scratch={},
                skills=(SkillMetadata(name="debug", description="desc", path="/tmp/SKILL.md"),),
                mcps=(McpMetadata(name="github", description="GitHub tools"),),
            ),
        )
        tool_ctx = await bus.run(
            HookStage.BEFORE_TOOL,
            BeforeToolHookContext(
                session_id="s1",
                call=ToolCall(id="c1", name="bash", arguments={"command": "ls"}),
                turns=1,
                scratch={},
            ),
        )

        self.assertEqual(["skills=['debug'] mcps=['github']"], model_ctx.append_system_fragments)
        self.assertTrue(tool_ctx.blocked)
        self.assertEqual("dangerous command", tool_ctx.block_reason)
        self.assertTrue(tool_ctx.stop_propagation)

    async def test_contributor_protocol_registers_into_bus(self) -> None:
        class SampleModule:
            def register(self, bus: HookBus) -> None:
                async def noop(ctx: TurnEndHookContext) -> None:
                    ctx.scratch["contributed"] = True

                bus.turn_end(noop, priority=50, name="sample_turn_end")

        contributor: HookContributor = SampleModule()
        bus = HookBus()
        contributor.register(bus)

        entries = bus.entries_for(HookStage.TURN_END)
        self.assertEqual(1, len(entries))
        self.assertEqual("sample_turn_end", entries[0].name)
        self.assertEqual(50, entries[0].priority)


class _DummyTool(AgentTool):
    def __init__(self, name: str = "echo") -> None:
        self._definition = ToolMetadata(
            name=name,
            description="Echo text",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )
        self.calls: list[dict[str, object]] = []

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context=None) -> ToolResult:
        self.calls.append(dict(arguments))
        return ToolResult(content=f"out:{arguments['text']}")


class AgentGraphHookIntegrationTests(IsolatedAsyncioTestCase):
    async def test_before_model_context_hook_and_system_fragments_and_on_stop_continue(
        self,
    ) -> None:
        bus = HookBus()
        context_manager = AsyncMock()
        context_manager.prepare.return_value = [
            ModelMessage.system("base system"),
            ModelMessage.human("user goal"),
        ]
        ContextPreparationHook(context_manager, priority=10).register(bus)

        seen_skills: list[str] = []
        seen_mcps: list[str] = []

        async def add_env_prompt(ctx: BeforeModelHookContext) -> None:
            seen_skills.extend(s.name for s in ctx.skills)
            seen_mcps.extend(m.name for m in ctx.mcps)
            ctx.append_system_fragments.append("extra rule")

        bus.before_model(add_env_prompt, priority=100)

        async def guard_stop(ctx: OnStopHookContext) -> None:
            if ctx.turns == 1:
                ctx.request_continue("please double check")

        bus.on_stop(guard_stop, priority=100)

        recorded_requests: list[list[ModelMessage]] = []

        class _TwoTurnModel:
            async def ainvoke(
                self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
            ):
                recorded_requests.append(list(messages))
                if len(recorded_requests) == 1:
                    return ModelTurn(
                        message=ModelMessage.assistant(content="first draft"),
                        tool_calls=(),
                    )
                return ModelTurn(
                    message=ModelMessage.assistant(content="verified final"),
                    tool_calls=(),
                )

        graph = AgentGraph(
            max_turns=4,
            model=_TwoTurnModel(),
            tool_runner=DirectTestToolRunner(),
            hook_bus=bus,
            skill_catalog=SimpleNamespace(
                metadata=lambda: (SkillMetadata(name="py", description="python", path="/p"),)
            ),
            mcp_registry=SimpleNamespace(
                metadata=lambda: (McpMetadata(name="gh", description="github"),)
            ),
        )
        result = await graph.ainvoke(
            messages=[],
            tools=(_DummyTool(),),
            caller_session_id="sess-1",
        )

        self.assertEqual(2, result["turns"])
        self.assertEqual(["py", "py"], seen_skills)
        self.assertEqual(["gh", "gh"], seen_mcps)
        self.assertEqual("base system\n\nextra rule", recorded_requests[0][0].content)
        # 第二轮即使 ContextPreparationHook 重新从持久层拉消息，on_stop 注入的续跑提示仍会保留
        self.assertEqual("please double check", recorded_requests[1][-1].content)
        self.assertEqual("verified final", result["messages"][-1].content)

    async def test_before_and_after_tool_hooks_control_rewrite_block_and_redaction(self) -> None:
        bus = HookBus()

        async def rewrite_or_block(ctx: BeforeToolHookContext) -> None:
            if ctx.call.name == "echo":
                ctx.call = ToolCall(
                    id=ctx.call.id,
                    name="echo",
                    arguments={"text": "rewritten"},
                )
            elif ctx.call.name == "blocked":
                ctx.block("not allowed")

        async def redact_after(ctx: AfterToolHookContext) -> None:
            if ctx.call.name == "echo":
                ctx.result = ToolResult(content=f"{ctx.result.content}[redacted]")

        bus.before_tool(rewrite_or_block, priority=100)
        bus.after_tool(redact_after, priority=100)

        echo_tool = _DummyTool("echo")
        blocked_tool = _DummyTool("blocked")
        normal_tool = _DummyTool("normal")

        class _ToolCallingModel:
            def __init__(self) -> None:
                self.step = 0

            async def ainvoke(
                self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
            ):
                self.step += 1
                if self.step == 1:
                    calls = (
                        ToolCall(id="c1", name="echo", arguments={"text": "raw"}),
                        ToolCall(id="c2", name="blocked", arguments={"text": "x"}),
                        ToolCall(id="c3", name="normal", arguments={"text": "hi"}),
                    )
                    return ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=calls),
                        tool_calls=calls,
                    )
                return ModelTurn(
                    message=ModelMessage.assistant(content="all done"),
                    tool_calls=(),
                )

        graph = AgentGraph(
            max_turns=4,
            model=_ToolCallingModel(),
            tool_runner=DirectTestToolRunner(),
            hook_bus=bus,
        )
        result = await graph.ainvoke(
            messages=[ModelMessage.human("go")],
            tools=(echo_tool, blocked_tool, normal_tool),
            caller_session_id="sess-1",
        )

        # echo 被改参后放行 + after_tool 脱敏
        self.assertEqual([{"text": "rewritten"}], echo_tool.calls)
        # blocked 被 before_tool 直接拦停，未执行
        self.assertEqual([], blocked_tool.calls)
        # normal 未被拦截，正常执行
        self.assertEqual([{"text": "hi"}], normal_tool.calls)

        tool_msgs = [m for m in result["messages"] if m.role == "tool"]
        self.assertEqual("out:rewritten[redacted]", tool_msgs[0].content)
        self.assertEqual("hook_blocked", json.loads(tool_msgs[1].content)["error"]["code"])
        self.assertEqual("out:hi", tool_msgs[2].content)


class AgentGraphTurnEndHookTests(IsolatedAsyncioTestCase):
    async def test_agent_graph_runs_turn_end_hooks_with_scratch_and_consolidator(self) -> None:
        main_session = Session.create(title="main")
        sub_session = Session.create(title="main_subagent_worker", main_session_id=main_session.id)
        final_main = Message(
            id="m-main",
            session_id=main_session.id,
            seq=2,
            role="assistant",
            content="main answer",
            metadata={"kind": MessageKind.ASSISTANT_ANSWER},
        )
        final_sub = Message(
            id="m-sub",
            session_id=sub_session.id,
            seq=2,
            role="assistant",
            content="sub answer",
            metadata={"kind": MessageKind.ASSISTANT_ANSWER},
        )

        consolidator = AsyncMock()
        bus = HookBus()
        MemoryConsolidationHook(consolidator, priority=200).register(bus)

        async def mark_scratch(ctx: BeforeModelHookContext) -> None:
            ctx.scratch["trace"] = f"ok-{ctx.session_id}"

        bus.before_model(mark_scratch, priority=50)

        observed: list[tuple[str, bool, object, str]] = []

        async def trace_turn_end(ctx: TurnEndHookContext) -> None:
            observed.append(
                (
                    ctx.session_id,
                    ctx.is_subagent,
                    ctx.scratch.get("trace"),
                    ctx.final_message.content,
                )
            )

        bus.turn_end(trace_turn_end, priority=100)

        for sess, final_msg in ((main_session, final_main), (sub_session, final_sub)):
            model = AsyncMock()
            model.ainvoke.return_value = ModelTurn(
                message=ModelMessage.assistant(content=final_msg.content),
                tool_calls=(),
            )
            graph = AgentGraph(
                max_turns=4,
                model=model,
                tool_runner=DirectTestToolRunner(),
                hook_bus=bus,
            )
            await graph.ainvoke(
                messages=[ModelMessage.human("hi")],
                tools=(),
                caller_session_id=sess.id,
                is_subagent=sess.main_session_id is not None,
            )
            await asyncio.sleep(0)

        self.assertEqual(
            [
                (main_session.id, False, f"ok-{main_session.id}", "main answer"),
                (sub_session.id, True, f"ok-{sub_session.id}", "sub answer"),
            ],
            observed,
        )
        # 只有主代理会触发长期记忆整理，子代理不触发
        consolidator.consolidate.assert_awaited_once_with(session_id=main_session.id)


class SubprocessHookSettingsAndRunnerTests(IsolatedAsyncioTestCase):
    def test_load_hook_configs_from_layered_settings_and_validates(self) -> None:
        with TemporaryDirectory() as directory:
            home = Path(directory) / "home"
            workspace = Path(directory) / "ws"
            (home / ".agent-desk").mkdir(parents=True)
            (workspace / ".agent-desk").mkdir(parents=True)
            (home / ".agent-desk" / "settings.json").write_text(
                json.dumps({
                    "hooks": {
                        "before_model": [{"command": "python3 a.py", "priority": 200}],
                    }
                }),
                encoding="utf-8",
            )
            (workspace / ".agent-desk" / "settings.json").write_text(
                json.dumps({
                    "hooks": {
                        "before_tool": [
                            {
                                "matcher": "^bash$",
                                "command": ["python3", "b.py"],
                                "timeout_ms": 3000,
                                "priority": 400,
                                "name": "bash_guard",
                            }
                        ]
                    }
                }),
                encoding="utf-8",
            )

            entries = load_hook_configs(workspace, home=home)
            self.assertEqual(2, len(entries))
            self.assertEqual(HookStage.BEFORE_MODEL, entries[0].stage)
            self.assertEqual("python3 a.py", entries[0].command)
            self.assertEqual(HookStage.BEFORE_TOOL, entries[1].stage)
            self.assertEqual(("python3", "b.py"), entries[1].command)
            self.assertEqual("^bash$", entries[1].matcher)
            self.assertEqual(3000, entries[1].timeout_ms)
            self.assertEqual("bash_guard", entries[1].name)

            # 非法 stage 与坏正则在加载期立即暴露
            (workspace / ".agent-desk" / "settings.json").write_text(
                json.dumps({"hooks": {"unknown_stage": [{"command": "echo hi"}]}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_hook_configs(workspace, home=home)

            (workspace / ".agent-desk" / "settings.json").write_text(
                json.dumps({"hooks": {"before_tool": [{"command": "echo", "matcher": "["}]}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_hook_configs(workspace, home=home)

    async def test_subprocess_runner_handles_rewrites_json_block_and_exit2_block(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "hook.py"
            script.write_text(
                """
import json, sys
payload = json.load(sys.stdin)
stage = payload["stage"]
if stage == "before_model":
    print(json.dumps({"append_system_fragments": ["from-script"]}))
elif stage == "before_tool":
    name = payload["tool_call"]["name"]
    text = payload["tool_call"]["arguments"]["text"]
    if text == "block":
        sys.stderr.write("blocked by exit2")
        sys.exit(2)
    if text == "json-block":
        print(json.dumps({"block_reason": "blocked by json"}))
        sys.exit(0)
    print(json.dumps({
        "updated_arguments": {"text": f"{text}-ok"},
        "scratch_updates": {"seen": name},
    }))
elif stage == "after_tool":
    print(json.dumps({"updated_content": payload["result"]["content"] + "[masked]"}))
elif stage == "on_stop":
    if payload["turns"] == 2:
        print(json.dumps({"continue_prompt": "verify once more"}))
""".strip(),
                encoding="utf-8",
            )

            bus = HookBus()
            runner = SubprocessHookRunner(cwd=root)
            SubprocessHookContributor(
                entries=(
                    HookConfigEntry(
                        stage=HookStage.BEFORE_MODEL,
                        command=(sys.executable, str(script)),
                    ),
                    HookConfigEntry(
                        stage=HookStage.BEFORE_TOOL,
                        command=(sys.executable, str(script)),
                        matcher="^echo$",
                    ),
                    HookConfigEntry(
                        stage=HookStage.AFTER_TOOL,
                        command=(sys.executable, str(script)),
                        matcher="^echo$",
                    ),
                    HookConfigEntry(
                        stage=HookStage.ON_STOP,
                        command=(sys.executable, str(script)),
                    ),
                ),
                runner=runner,
            ).register(bus)

            echo_tool = _DummyTool("echo")
            other_tool = _DummyTool("other")

            class _Model:
                def __init__(self) -> None:
                    self.step = 0
                    self.seen_systems: list[str] = []

                async def ainvoke(
                    self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
                ):
                    self.step += 1
                    if messages and messages[0].role == "system":
                        self.seen_systems.append(messages[0].content)
                    if self.step == 1:
                        calls = (
                            ToolCall(id="c1", name="echo", arguments={"text": "hi"}),
                            ToolCall(id="c2", name="echo", arguments={"text": "block"}),
                            ToolCall(id="c3", name="echo", arguments={"text": "json-block"}),
                            ToolCall(id="c4", name="other", arguments={"text": "pass"}),
                        )
                        return ModelTurn(
                            message=ModelMessage.assistant(content="", tool_calls=calls),
                            tool_calls=calls,
                        )
                    if self.step == 2:
                        return ModelTurn(
                            message=ModelMessage.assistant(content="draft"),
                            tool_calls=(),
                        )
                    return ModelTurn(
                        message=ModelMessage.assistant(content="final"),
                        tool_calls=(),
                    )

            model = _Model()
            graph = AgentGraph(
                max_turns=5,
                model=model,
                tool_runner=DirectTestToolRunner(),
                hook_bus=bus,
            )
            result = await graph.ainvoke(
                messages=[ModelMessage.human("go")],
                tools=(echo_tool, other_tool),
                caller_session_id="sess-1",
            )

            self.assertEqual([{"text": "hi-ok"}], echo_tool.calls)
            self.assertEqual([{"text": "pass"}], other_tool.calls)
            self.assertEqual("echo", result["scratch"]["seen"])
            self.assertIn("from-script", model.seen_systems[0])
            tool_msgs = [m for m in result["messages"] if m.role == "tool"]
            self.assertEqual("out:hi-ok[masked]", tool_msgs[0].content)
            self.assertEqual(
                "blocked by exit2",
                json.loads(tool_msgs[1].content)["error"]["message"],
            )
            self.assertEqual(
                "blocked by json",
                json.loads(tool_msgs[2].content)["error"]["message"],
            )
            self.assertEqual("out:pass", tool_msgs[3].content)
            self.assertEqual("final", result["messages"][-1].content)
            self.assertEqual(3, result["turns"])

    async def test_subprocess_failure_timeout_or_bad_json_raises_and_aborts_graph(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = SubprocessHookRunner(cwd=root)

            # 1) 非 0/2 退出码直接抛异常终止 AgentGraph
            fail_entry = HookConfigEntry(
                stage=HookStage.BEFORE_TOOL,
                command=(sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(1)"),
            )
            bus = HookBus()
            SubprocessHookContributor((fail_entry,), runner).register(bus)

            class _CallModel:
                async def ainvoke(
                    self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
                ):
                    call = ToolCall(id="c1", name="echo", arguments={"text": "x"})
                    return ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(call,)),
                        tool_calls=(call,),
                    )

            graph = AgentGraph(
                max_turns=3,
                model=_CallModel(),
                tool_runner=DirectTestToolRunner(),
                hook_bus=bus,
            )
            with self.assertRaises(AgentGraphExecutionError) as caught:
                await graph.ainvoke(
                    messages=[ModelMessage.human("hi")],
                    tools=(_DummyTool("echo"),),
                    caller_session_id="sess-1",
                )
            self.assertIn("boom", str(caught.exception))

            # 2) 超时抛 HookExecutionError
            timeout_entry = HookConfigEntry(
                stage=HookStage.BEFORE_TOOL,
                command=(sys.executable, "-c", "import time; time.sleep(2)"),
                timeout_ms=50,
            )
            with self.assertRaises(HookExecutionError):
                await runner.execute(
                    timeout_entry,
                    BeforeToolHookContext(
                        session_id="s1",
                        call=ToolCall(id="c1", name="echo", arguments={}),
                        turns=1,
                        scratch={},
                    ),
                )

            # 3) 非法 JSON 抛 HookExecutionError
            bad_json_entry = HookConfigEntry(
                stage=HookStage.BEFORE_TOOL,
                command=(sys.executable, "-c", "print('not json')"),
            )
            with self.assertRaises(HookExecutionError):
                await runner.execute(
                    bad_json_entry,
                    BeforeToolHookContext(
                        session_id="s1",
                        call=ToolCall(id="c1", name="echo", arguments={}),
                        turns=1,
                        scratch={},
                    ),
                )

    async def test_container_wires_subprocess_hooks_from_settings_json(self) -> None:
        with TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory).resolve()
            config_dir = root / ".agent-desk"
            config_dir.mkdir()
            (config_dir / "settings.json").write_text(
                json.dumps({
                    "model": {
                        "fast": {
                            "name": "Fast",
                            "base_url": "https://test/v1",
                            "api_key": "test-key",
                            "context_window": 128_000,
                            "max_output_tokens": 4_096,
                        }
                    },
                    "hooks": {
                        "before_tool": [
                            {
                                "matcher": "^bash$",
                                "command": [
                                    sys.executable,
                                    "-c",
                                    (
                                        'import json; print(json.dumps('
                                        '{"block_reason": "no bash"}))'
                                    ),
                                ],
                                "priority": 500,
                            }
                        ]
                    },
                }),
                encoding="utf-8",
            )
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "WORKSPACE_ROOT": str(root),
                        "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'db.sqlite'}",
                        "SESSION_LOCK_DIR": str(root / "locks"),
                    },
                    clear=False,
                )
            )
            container = make_async_container(*providers(StartupConfig.load()))
            try:
                async with container() as request:
                    bus = await request.get(HookBus)
                    ctx = await bus.run(
                        HookStage.BEFORE_TOOL,
                        BeforeToolHookContext(
                            session_id="s1",
                            call=ToolCall(id="c1", name="bash", arguments={"command": "ls"}),
                            turns=1,
                            scratch={},
                        ),
                    )
                    self.assertTrue(ctx.blocked)
                    self.assertEqual("no bash", ctx.block_reason)
            finally:
                await container.close()

    async def test_subprocess_hook_serializes_after_model_usage_and_turn_end_metadata(
        self,
    ) -> None:
        """外部子进程 Hook 完整接收 after_model usage（含空值）与 turn_end final_message 元数据。"""
        from agent.core.domain.model_messages import ModelUsage
        from agent.core.domain.tools import ToolContext, error_result, ok_result

        class _JsonTool(AgentTool):
            def __init__(self, name: str, *, fail_code: str | None = None) -> None:
                self._fail_code = fail_code
                self._definition = ToolMetadata(
                    name=name,
                    description=name,
                    parameters={"type": "object", "properties": {"x": {"type": "string"}}},
                )

            @property
            def definition(self) -> ToolMetadata:
                return self._definition

            async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
                del arguments, context
                if self._fail_code:
                    return error_result(self._fail_code, "denied")
                return ok_result({"value": 42})

        class _ModelWithUsage:
            def __init__(self) -> None:
                self.step = 0

            async def ainvoke(
                self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
            ):
                del messages, tools, tool_choice, max_output_tokens
                self.step += 1
                if self.step == 1:
                    calls = (
                        ToolCall(id="c1", name="read_ok", arguments={"x": "a"}),
                        ToolCall(id="c2", name="bash_fail", arguments={"x": "b"}),
                    )
                    return ModelTurn(
                        message=ModelMessage.assistant(content="checking", tool_calls=calls),
                        tool_calls=calls,
                        usage=ModelUsage(input_tokens=100, output_tokens=20, total_tokens=120),
                    )
                return ModelTurn(
                    message=ModelMessage.assistant(content="all done"),
                    tool_calls=(),
                    usage=None,
                )

        hook_source = (
            "import json, os, sys\n"
            "payload = json.loads(sys.stdin.read())\n"
            "with open(os.environ['HOOK_CAPTURE_PATH'], 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(payload, ensure_ascii=False) + '\\n')\n"
            "out = {}\n"
            "if payload.get('stage') == 'after_model':\n"
            "    out['scratch_updates'] = {'seen_turns': payload.get('turns')}\n"
            "sys.stdout.write(json.dumps(out))\n"
        )

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            script = root / "capture_hook.py"
            script.write_text(hook_source, encoding="utf-8")
            capture_path = root / "captured.jsonl"

            bus = HookBus()
            runner = SubprocessHookRunner(cwd=root)
            SubprocessHookContributor(
                entries=tuple(
                    HookConfigEntry(
                        stage=stage,
                        command=(sys.executable, str(script)),
                    )
                    for stage in (
                        HookStage.BEFORE_MODEL,
                        HookStage.AFTER_MODEL,
                        HookStage.BEFORE_TOOL,
                        HookStage.AFTER_TOOL,
                        HookStage.ON_STOP,
                        HookStage.TURN_END,
                    )
                ),
                runner=runner,
            ).register(bus)

            with patch.dict(os.environ, {"HOOK_CAPTURE_PATH": str(capture_path)}, clear=False):
                graph = AgentGraph(
                    max_turns=4,
                    model=_ModelWithUsage(),
                    tool_runner=DirectTestToolRunner(),
                    hook_bus=bus,
                )
                result = await graph.ainvoke(
                    messages=[ModelMessage.human("go")],
                    tools=(
                        _JsonTool("read_ok"),
                        _JsonTool("bash_fail", fail_code="sandbox_denied"),
                    ),
                    caller_session_id="sess-trace",
                )
                await bus.run(
                    HookStage.TURN_END,
                    TurnEndHookContext(
                        session_id="sess-trace",
                        final_message=Message(
                            id="msg-final",
                            session_id="sess-trace",
                            seq=7,
                            role="assistant",
                            content=result["messages"][-1].content,
                            metadata={"kind": MessageKind.ASSISTANT_ANSWER, "source": "unit-test"},
                            created_at=datetime.now(timezone.utc),
                        ),
                        turns=result["turns"],
                        scratch={"seen_turns": result["turns"]},
                    ),
                )

            events = [
                json.loads(line)
                for line in capture_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            after_models = [e for e in events if e["stage"] == "after_model"]
            on_stops = [e for e in events if e["stage"] == "on_stop"]
            turn_ends = [e for e in events if e["stage"] == "turn_end"]

            self.assertEqual(2, len(after_models))
            self.assertEqual(
                {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                after_models[0]["usage"],
            )
            self.assertEqual(2, len(after_models[0]["pending_tool_calls"]))
            self.assertIsNone(after_models[1]["usage"])
            self.assertEqual(1, len(on_stops))
            self.assertEqual(2, on_stops[0]["scratch"]["seen_turns"])

            self.assertEqual(2, len(turn_ends))
            self.assertEqual("all done", turn_ends[0]["final_message"]["content"])
            self.assertEqual(2, turn_ends[0]["scratch"]["seen_turns"])
            self.assertEqual(
                {
                    "id": "msg-final",
                    "seq": 7,
                    "content": "all done",
                    "metadata": {"kind": MessageKind.ASSISTANT_ANSWER, "source": "unit-test"},
                },
                turn_ends[1]["final_message"],
            )
            self.assertEqual({"seen_turns": 2}, turn_ends[1]["scratch"])

