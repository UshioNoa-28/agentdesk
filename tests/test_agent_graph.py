from __future__ import annotations

import asyncio
import json
from unittest import IsolatedAsyncioTestCase

from agent.core.application.graph.agent_graph import AgentGraph, AgentGraphExecutionError
from agent.core.application.graph.state import AgentState, PreparedToolCall
from agent.core.application.hooks import HookBus, MessagePersistenceHook
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ModelUsage, ToolCall
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
)
from agent.modules.mcp import (
    ExecuteMcpTool,
    ListMcpTool,
    LoadMcpTool,
    McpToolListing,
    McpToolSummary,
)
from tests.tool_runner_support import DirectTestToolRunner


class _FakeMessageService:
    """测试专用的简易消息服务，记录落库消息与元数据。"""

    def __init__(self, messages: list[tuple[ModelMessage, dict[str, object]]]) -> None:
        self.messages = messages

    async def add(
        self,
        *,
        session_id: str,
        message: ModelMessage,
        metadata: dict[str, object] | None = None,
    ) -> Message:
        meta = dict(metadata or {})
        self.messages.append((message, meta))
        return Message.create(
            session_id=session_id,
            seq=len(self.messages),
            message=message,
            metadata=meta,
        )


def _graph(
    model: object | None = None,
    persisted: list[tuple[ModelMessage, dict[str, object]]] | None = None,
) -> AgentGraph:
    bus = HookBus()
    if persisted is not None:
        MessagePersistenceHook(_FakeMessageService(persisted), priority=200).register(bus)
    return AgentGraph(
        max_turns=4,
        model=model or _AnswerOnlyModel(),  # type: ignore[arg-type]
        tool_runner=DirectTestToolRunner(),
        hook_bus=bus,
    )


class AgentGraphTests(IsolatedAsyncioTestCase):
    async def test_model_can_answer_with_only_fixed_meta_tools(self) -> None:
        model = _AnswerOnlyModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("你好")],
            tools=(
                _ExampleTool("list_mcp"),
                _ExampleTool("load_skill"),
                _ExampleTool("execute_mcp"),
            ),
            caller_session_id="test-session",
        )

        self.assertEqual("普通回答", result["messages"][-1].content)
        self.assertEqual(
            [["list_mcp", "load_skill", "execute_mcp"]],
            model.tool_names,
        )

    async def test_catalog_then_schema_then_execute_mcp(self) -> None:
        registry = _FakeMcpRegistry()
        model = _DiscoveryModel()
        persisted: list[tuple[ModelMessage, dict[str, object]]] = []

        result = await _graph(model, persisted).ainvoke(
            messages=[ModelMessage.human("echo Anna")],
            tools=(
                ListMcpTool(registry),
                LoadMcpTool(registry),
                _ExampleTool("load_skill"),
                ExecuteMcpTool(registry),
            ),
            caller_session_id="test-session",
        )

        self.assertEqual("done", result["messages"][-1].content)
        self.assertEqual(
            [
                ["list_mcp", "load_mcp", "load_skill", "execute_mcp"],
                ["list_mcp", "load_mcp", "load_skill", "execute_mcp"],
                ["list_mcp", "load_mcp", "load_skill", "execute_mcp"],
                ["list_mcp", "load_mcp", "load_skill", "execute_mcp"],
            ],
            model.tool_names,
        )
        tool_results = [message for message, _ in persisted if message.role == "tool"]
        catalog = json.loads(tool_results[0].content)
        schema = json.loads(tool_results[1].content)
        self.assertTrue(catalog["ok"])
        self.assertNotIn("parameters", catalog["tools"][0])
        self.assertEqual("echo", schema["tools"][0]["definition"]["name"])
        self.assertEqual("hello Anna", tool_results[2].content)
        self.assertEqual(
            MessageKind.MCP_TOOL_DEFINITION,
            [meta["kind"] for msg, meta in persisted if msg.role == "tool"][0],
        )
        self.assertEqual("hello Anna", model.tool_contexts[-1])

    async def test_model_failure_keeps_completed_messages_but_creates_no_failure_message(
        self,
    ) -> None:
        persisted: list[tuple[ModelMessage, dict[str, object]]] = []
        with self.assertRaises(AgentGraphExecutionError) as raised:
            await _graph(_FailAfterToolModel(), persisted).ainvoke(
                messages=[ModelMessage.human("run")],
                tools=(_ExampleTool("execute_mcp"),),
                caller_session_id="test-session",
            )

        self.assertEqual("model failed", str(raised.exception))
        self.assertEqual(["assistant", "tool"], [message.role for message, _ in persisted])

    async def test_multiple_calls_stay_in_one_assistant_message_and_each_has_tool_result(
        self,
    ) -> None:
        persisted: list[tuple[ModelMessage, dict[str, object]]] = []
        result = await _graph(_TwoCallModel(), persisted).ainvoke(
            messages=[ModelMessage.human("two")],
            tools=(_ExampleTool("execute_mcp"),),
            caller_session_id="test-session",
        )

        assistant_calls = [message for message, _ in persisted if message.tool_calls]
        self.assertEqual(1, len(assistant_calls))
        self.assertEqual(("a", "b"), tuple(call.id for call in assistant_calls[0].tool_calls))
        tool_messages = [message for message, _ in persisted if message.role == "tool"]
        self.assertEqual(("a", "b"), tuple(message.tool_call_id for message in tool_messages))
        self.assertEqual("done", result["messages"][-1].content)

    async def test_graph_turn_without_tools_reaches_on_stop_and_finishes(self) -> None:
        """无工具调用的单轮问答顺畅穿过 before_model -> on_stop -> 结束。"""
        model = _AnswerOnlyModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("你好")],
            tools=(),
            caller_session_id="test-session",
        )
        self.assertEqual("普通回答", result["messages"][-1].content)
        self.assertEqual(1, result["turns"])

    async def test_graph_turn_with_tools_loops_and_finishes_at_on_stop(self) -> None:
        """带工具调用的轮次正确流经 before_tool -> execute_tools 并最终在 on_stop 结束。"""
        model = _OneCallThenAnswerModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("call once")],
            tools=(_ExampleTool("execute_mcp"),),
            caller_session_id="test-session",
        )
        self.assertEqual("done", result["messages"][-1].content)
        self.assertEqual(2, result["turns"])

    async def test_send_message_to_main_marks_sent_to_main(self) -> None:
        model = _ReportThenAnswerModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("report")],
            tools=(_SendMessageTool(ok=True),),
            caller_session_id="test-session",
        )

        self.assertTrue(result["sent_to_main"])

    async def test_failed_send_message_does_not_mark_sent_to_main(self) -> None:
        model = _ReportThenAnswerModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("report")],
            tools=(_SendMessageTool(ok=False),),
            caller_session_id="test-session",
        )

        self.assertFalse(result["sent_to_main"])

    async def test_plain_answer_without_send_message_leaves_sent_to_main_false(self) -> None:
        result = await _graph(_AnswerOnlyModel()).ainvoke(
            messages=[ModelMessage.human("hello")],
            tools=(_SendMessageTool(),),
            caller_session_id="test-session",
        )

        self.assertFalse(result["sent_to_main"])

    async def test_ask_user_continues_same_turn_and_reconsults_model(self) -> None:
        """重构后 ask_user 不再终止本轮：结果回填后 after_tool→before_model,模型再被调一次。"""
        model = _AskThenContinueModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("help")],
            tools=(_ExampleTool("ask_user"), _ExampleTool("execute_mcp")),
            caller_session_id="test-session",
        )

        self.assertEqual(2, model.turn)
        last = result["messages"][-1]
        self.assertEqual("assistant", last.role)
        self.assertEqual("第二轮继续回答", last.content)

    async def test_route_after_model_routes_to_tool_or_on_stop(self) -> None:
        """无待执行工具时进入 on_stop，有待执行工具时流向 before_tool。"""
        graph = _graph()
        self.assertEqual("on_stop", await graph._route_after_model(AgentState()))

        with_tools = AgentState(
            prepared_tool_calls=[
                PreparedToolCall(call=ToolCall("c", "execute_mcp", {}))
            ]
        )
        self.assertEqual("before_tool", await graph._route_after_model(with_tools))

    async def test_route_on_stop_defaults_to_finish(self) -> None:
        """on_stop 默认路由到 finish 正常结束。"""
        graph = _graph()
        self.assertEqual("finish", await graph._route_on_stop(AgentState()))

    async def test_ask_user_mixed_batch_runs_all_calls_then_continues(self) -> None:
        """同轮混调:ask_user 之后的调用照常执行完;本轮继续,模型再被调一次收尾。"""
        model = _AskMixedWithAnotherModel()
        result = await _graph(model).ainvoke(
            messages=[ModelMessage.human("help")],
            tools=(_ExampleTool("ask_user"), _ExampleTool("execute_mcp")),
            caller_session_id="test-session",
        )

        self.assertEqual(2, model.turn)
        roles = [(message.role, message.tool_name) for message in result["messages"]]
        self.assertEqual(
            [
                ("human", None),
                ("assistant", None),
                ("tool", "ask_user"),
                ("tool", "execute_mcp"),
                ("assistant", None),
            ],
            roles,
        )


class _AnswerOnlyModel:
    def __init__(self) -> None:
        self.tool_names: list[list[str]] = []

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.tool_names.append([tool.name for tool in tools])
        return ModelTurn(message=ModelMessage.assistant(content="普通回答"), tool_calls=())


class _AskThenContinueModel:
    """第一轮调 ask_user；本轮不结束,after_tool 回 before_model,故第二轮被再调一次。"""

    def __init__(self) -> None:
        self.turn = 0

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            call = ToolCall(
                id="ask-1",
                name="ask_user",
                arguments={"question": "q?", "options": ["a", "b"]},
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="q?", tool_calls=(call,)),
                tool_calls=(call,),
            )
        return ModelTurn(message=ModelMessage.assistant(content="第二轮继续回答"), tool_calls=())


class _AskMixedWithAnotherModel:
    """一次回复里 ask_user 在前、普通工具在后：两者都执行完后本轮继续,第二轮再被调。"""

    def __init__(self) -> None:
        self.turn = 0

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = (
                ToolCall(id="ask-1", name="ask_user", arguments={"question": "q?"}),
                ToolCall(id="exec-1", name="execute_mcp", arguments={"name": "x"}),
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="q?", tool_calls=calls),
                tool_calls=calls,
            )
        return ModelTurn(message=ModelMessage.assistant(content="第二轮继续回答"), tool_calls=())


class _SendMessageTool(AgentTool):
    """模拟 send_message：ok 由构造参数决定，content 是可解析的 JSON。"""

    def __init__(self, ok: bool = True) -> None:
        self._ok = ok
        self._definition = ToolMetadata(
            name="send_message",
            description="send a message",
            parameters={
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "message": {"type": "string"},
                },
            },
        )

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context=None) -> ToolResult:
        return ToolResult(
            content=json.dumps({"ok": self._ok, "recipient": arguments.get("recipient")})
        )


class _ReportThenAnswerModel:
    """第一轮发 send_message(recipient='main_agent')，第二轮给出最终文本。"""

    def __init__(self) -> None:
        self._turn = 0

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self._turn += 1
        if self._turn == 1:
            call = ToolCall(
                id="report-1",
                name="send_message",
                arguments={"recipient": "main_agent", "message": "done"},
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
            )
        return ModelTurn(message=ModelMessage.assistant(content="final"), tool_calls=())


class _ExampleTool(AgentTool):
    def __init__(self, name: str) -> None:
        self._definition = ToolMetadata(
            name=name,
            description="Echo a name",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}},
        )

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context=None) -> ToolResult:
        return ToolResult(content=f"hello {arguments.get('name', '')}")


class _OneCallThenAnswerModel:
    def __init__(self) -> None:
        self.turn = 0
        self.tool_contexts: list[str] = []

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.tool_contexts.extend(
            message.content for message in messages if message.role == "tool"
        )
        self.turn += 1
        if self.turn == 1:
            call = ToolCall(id="execute-1", name="execute_mcp", arguments={})
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
            )
        return ModelTurn(message=ModelMessage.assistant(content="done"), tool_calls=())


class _FakeMcpRegistry:
    def list_tools(self, *, mcp: str, query: str | None, limit: int) -> McpToolListing:
        if mcp != "example":
            raise ValueError("Unknown MCP server")
        return McpToolListing(1, True, (McpToolSummary("echo", "Echo a name"),))

    def get_tool(self, *, mcp: str, tool: str) -> ToolMetadata:
        if mcp != "example" or tool != "echo":
            raise ValueError(f"MCP server '{mcp}' has no tool named '{tool}'")
        return ToolMetadata(
            name="echo",
            description="Echo a name",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}},
        )

    async def execute_tool(self, *, mcp: str, tool: str, arguments):
        if mcp != "example" or tool != "echo":
            return ToolResult(content="unknown")
        return ToolResult(content=f"hello {arguments['name']}")


class _DiscoveryModel:
    def __init__(self) -> None:
        self.turn = 0
        self.tool_names: list[list[str]] = []
        self.tool_contexts: list[str] = []

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.tool_names.append([tool.name for tool in tools])
        self.tool_contexts.extend(
            message.content for message in messages if message.role == "tool"
        )
        self.turn += 1
        if self.turn == 1:
            call = ToolCall(
                id="list-1",
                name="list_mcp",
                arguments={"mcp": "example", "query": "echo a name"},
            )
        elif self.turn == 2:
            call = ToolCall(
                id="load-1",
                name="load_mcp",
                arguments={"tools": [{"mcp": "example", "tool": "echo"}]},
            )
        elif self.turn == 3:
            call = ToolCall(
                id="execute-1",
                name="execute_mcp",
                arguments={"mcp": "example", "tool": "echo", "arguments": {"name": "Anna"}},
            )
        else:
            return ModelTurn(message=ModelMessage.assistant(content="done"), tool_calls=())
        return ModelTurn(
            message=ModelMessage.assistant(content="", tool_calls=(call,)),
            tool_calls=(call,),
        )


class _FailAfterToolModel:
    def __init__(self) -> None:
        self.turn = 0

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            call = ToolCall(id="execute-1", name="execute_mcp", arguments={"name": "Anna"})
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
            )
        raise RuntimeError("model failed")


class _TwoCallModel:
    def __init__(self) -> None:
        self.turn = 0

    async def ainvoke(
        self, *, messages, tools, tool_choice=None, max_output_tokens=None
    ) -> ModelTurn:
        self.turn += 1
        if self.turn == 1:
            calls = (
                ToolCall(id="a", name="execute_mcp", arguments={"name": "A"}),
                ToolCall(id="b", name="execute_mcp", arguments={"name": "B"}),
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=calls),
                tool_calls=calls,
                usage=ModelUsage(input_tokens=10, output_tokens=2, total_tokens=12),
            )
        return ModelTurn(
            message=ModelMessage.assistant(content="done"),
            tool_calls=(),
            usage=ModelUsage(input_tokens=20, output_tokens=3, total_tokens=23),
        )


class AgentGraphParallelToolsTests(IsolatedAsyncioTestCase):
    async def test_parallel_tools_complete_out_of_order_but_persist_in_call_order(
        self,
    ) -> None:
        started: list[str] = []
        finished: list[str] = []
        in_flight = 0
        max_in_flight = 0
        gate_a = asyncio.Event()
        gate_c = asyncio.Event()

        class _ParallelTool(AgentTool):
            def __init__(self) -> None:
                self._definition = ToolMetadata(
                    name="parallel_op",
                    description="Parallel test tool",
                    parameters={
                        "type": "object",
                        "properties": {"tag": {"type": "string"}},
                        "required": ["tag"],
                    },
                )

            @property
            def definition(self) -> ToolMetadata:
                return self._definition

            async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
                nonlocal in_flight, max_in_flight
                tag = str(arguments["tag"])
                started.append(tag)
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    if tag == "b":
                        # b 最先结束并放行 a，确保若串行执行这里会死锁超时
                        finished.append("b")
                        gate_a.set()
                        return ToolResult(content="result:b")
                    if tag == "a":
                        await asyncio.wait_for(gate_a.wait(), timeout=2.0)
                        finished.append("a")
                        gate_c.set()
                        return ToolResult(content="result:a")
                    await asyncio.wait_for(gate_c.wait(), timeout=2.0)
                    finished.append("c")
                    return ToolResult(content="result:c")
                finally:
                    in_flight -= 1

        class _ThreeCallModel:
            def __init__(self) -> None:
                self.seen_tool_messages: list[tuple[str | None, str]] = []
                self.turn = 0

            async def ainvoke(
                self, *, messages, tools=(), tool_choice=None, max_output_tokens=None
            ) -> ModelTurn:
                self.turn += 1
                if self.turn == 1:
                    calls = (
                        ToolCall(id="call-a", name="parallel_op", arguments={"tag": "a"}),
                        ToolCall(id="call-b", name="parallel_op", arguments={"tag": "b"}),
                        ToolCall(id="call-c", name="parallel_op", arguments={"tag": "c"}),
                    )
                    return ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=calls),
                        tool_calls=calls,
                    )
                self.seen_tool_messages = [
                    (msg.tool_call_id, msg.content)
                    for msg in messages
                    if msg.role == "tool"
                ]
                return ModelTurn(
                    message=ModelMessage.assistant(content="all done"),
                    tool_calls=(),
                )

        persisted: list[tuple[ModelMessage, dict[str, object]]] = []
        model = _ThreeCallModel()
        result = await _graph(model, persisted).ainvoke(
            messages=[ModelMessage.human("run parallel")],
            tools=(_ParallelTool(),),
            caller_session_id="sess-parallel",
        )

        self.assertGreaterEqual(max_in_flight, 2)
        self.assertEqual(["b", "a", "c"], finished)
        self.assertEqual(
            [
                ("call-a", "result:a"),
                ("call-b", "result:b"),
                ("call-c", "result:c"),
            ],
            model.seen_tool_messages,
        )
        persisted_tool_ids = [
            msg.tool_call_id for msg, _meta in persisted if msg.role == "tool"
        ]
        self.assertEqual(["call-a", "call-b", "call-c"], persisted_tool_ids)
        self.assertEqual("all done", result["messages"][-1].content)
