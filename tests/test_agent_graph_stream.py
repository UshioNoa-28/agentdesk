"""AgentGraph 流式路径：LangGraph messages + custom 流统一回调 on_event。

流式增量的产生机制：节点内 ``model.ainvoke`` 在 LangGraph 回调链上时自动
内部转流，messages 模式逐 chunk 上抛；工具事件经 ``get_stream_writer()``
走 custom 模式实时上抛。测试用实现了 ``_astream`` 的 LangChain 假模型模拟
生产里的 ``LangChainAgentModel -> ChatOpenAI`` 结构。
"""

from __future__ import annotations

from typing import Any, AsyncIterator, ClassVar
from unittest import IsolatedAsyncioTestCase

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from agent.core.application.graph.agent_graph import AgentGraph
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ToolCall
from agent.core.domain.streaming import AgentStreamEvent, TextDelta, ToolResultEvent
from agent.core.domain.tools import AgentTool, ToolMetadata, ToolResult
from tests.tool_runner_support import DirectTestToolRunner


class _TokenChatModel(BaseChatModel):
    """每次调用按序流式吐出预设 token，模拟 ChatOpenAI 内部转流。"""

    scripts: ClassVar[list[list[str]]] = [
        ["让我", "查一下"],
        ["完", "成"],
    ]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-token"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError("sync path unused")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.messages import AIMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        tokens = self.scripts[min(self.call_index, len(self.scripts) - 1)]
        self.call_index += 1
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="".join(tokens)))]
        )

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs) -> AsyncIterator:
        tokens = self.scripts[min(self.call_index, len(self.scripts) - 1)]
        self.call_index += 1
        for token in tokens:
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))


class _PortModel:
    """模拟 LangChainAgentModel：包装底层 chat model，决定工具调用。"""

    def __init__(self, underlying: Any) -> None:
        self._underlying = underlying

    async def ainvoke(self, *, messages, tools=(), tool_choice=None, max_output_tokens=None):
        response = await self._underlying.ainvoke([])
        if self._underlying.call_index == 1:
            call = ToolCall(id="call-1", name="echo", arguments={"name": "x"})
            return ModelTurn(
                message=ModelMessage.assistant(content=response.content, tool_calls=(call,)),
                tool_calls=(call,),
            )
        return ModelTurn(message=ModelMessage.assistant(content=response.content), tool_calls=())


class _EchoTool(AgentTool):
    def __init__(self) -> None:
        self._definition = ToolMetadata(
            name="echo",
            description="Echo a name",
            parameters={"type": "object", "properties": {"name": {"type": "string"}}},
        )

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context=None) -> ToolResult:
        return ToolResult(content=f"hello {arguments.get('name', '')}")


class AgentGraphStreamTests(IsolatedAsyncioTestCase):
    async def test_astream_invokes_callback_for_deltas_tool_events_and_final_state(self) -> None:
        events: list[AgentStreamEvent] = []
        graph = AgentGraph(
            max_turns=4,
            model=_PortModel(_TokenChatModel()),
            tool_runner=DirectTestToolRunner(),
        )

        result = await graph.astream(
            messages=[ModelMessage.human("hi")],
            tools=(_EchoTool(),),
            caller_session_id="session-1",
            on_event=events.append,
        )

        self.assertEqual(
            [
                TextDelta(content="让我"),
                TextDelta(content="查一下"),
                ToolCall(id="call-1", name="echo", arguments={"name": "x"}),
                ToolResultEvent(
                    call=ToolCall(id="call-1", name="echo", arguments={"name": "x"}),
                    content="hello x",
                ),
                TextDelta(content="完"),
                TextDelta(content="成"),
            ],
            events,
        )
        # 终态语义与 ainvoke 一致：最后一条 assistant 消息、turn 计数。
        self.assertEqual("完成", result["messages"][-1].content)
        self.assertEqual(2, result["turns"])

    async def test_ainvoke_path_is_unchanged_by_streaming_support(self) -> None:
        """非流式 ainvoke 行为不变：一次性调用，不产生事件。"""

        graph = AgentGraph(
            max_turns=4,
            model=_PortModel(_TokenChatModel()),
            tool_runner=DirectTestToolRunner(),
        )

        result = await graph.ainvoke(
            messages=[ModelMessage.human("hi")],
            tools=(_EchoTool(),),
            caller_session_id="session-1",
        )

        self.assertEqual("完成", result["messages"][-1].content)
        self.assertEqual(2, result["turns"])

    async def test_astream_without_callback_is_rejected(self) -> None:
        """astream 缺少合法回调直接拒绝，调用方应走 ainvoke。"""

        graph = AgentGraph(
            max_turns=4,
            model=_PortModel(_TokenChatModel()),
            tool_runner=DirectTestToolRunner(),
        )

        with self.assertRaises(ValueError):
            await graph.astream(
                messages=[ModelMessage.human("hi")],
                tools=(_EchoTool(),),
                caller_session_id="session-1",
                on_event=None,  # type: ignore[arg-type]
            )
