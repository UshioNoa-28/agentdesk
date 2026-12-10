from __future__ import annotations

from unittest import IsolatedAsyncioTestCase

from agent.core.application.hooks import HookBus, MessagePersistenceHook
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    HookStage,
)
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelUsage, ToolCall
from agent.core.domain.tools import ToolResult


class _Messages:
    def __init__(self) -> None:
        self.items: list[Message] = []

    async def add(self, *, session_id, message, metadata=None) -> Message:
        stored = Message.create(
            session_id=session_id,
            seq=len(self.items) + 1,
            message=message,
            metadata=metadata,
        )
        self.items.append(stored)
        return stored


class MessagePersistenceHookTests(IsolatedAsyncioTestCase):
    async def test_after_model_persists_kind_and_usage_metadata(self) -> None:
        messages = _Messages()
        bus = HookBus()
        MessagePersistenceHook(messages, priority=200).register(bus)
        call = ToolCall(id="call-1", name="execute_mcp", arguments={})
        ctx = AfterModelHookContext(
            session_id="session-1",
            messages=[],
            assistant_message=ModelMessage.assistant(content="", tool_calls=(call,)),
            pending_tool_calls=[call],
            turns=1,
            scratch={},
            usage=ModelUsage(input_tokens=10, output_tokens=2, total_tokens=12),
        )

        await bus.run(HookStage.AFTER_MODEL, ctx)

        self.assertEqual(1, len(messages.items))
        stored = messages.items[0]
        self.assertEqual(MessageKind.ASSISTANT_TOOL_CALL.value, stored.metadata["kind"])
        self.assertEqual(
            {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            stored.metadata["usage"],
        )

    async def test_after_tool_persists_raw_and_denied_results(self) -> None:
        messages = _Messages()
        bus = HookBus()
        MessagePersistenceHook(messages, priority=200).register(bus)

        await bus.run(
            HookStage.AFTER_TOOL,
            AfterToolHookContext(
                session_id="session-1",
                call=ToolCall(id="call-1", name="execute_mcp", arguments={}),
                result=ToolResult(content="untrusted result"),
                turns=1,
                scratch={},
                run_hooks=True,
            ),
        )
        await bus.run(
            HookStage.AFTER_TOOL,
            AfterToolHookContext(
                session_id="session-1",
                call=ToolCall(id="call-2", name="bash", arguments={"command": "rm -rf /"}),
                result=ToolResult(content="denied by hook"),
                turns=1,
                scratch={},
                run_hooks=False,
            ),
        )

        self.assertEqual(2, len(messages.items))
        self.assertEqual("untrusted result", messages.items[0].content)
        self.assertEqual(MessageKind.TOOL_RESULT.value, messages.items[0].metadata["kind"])
        self.assertEqual("denied by hook", messages.items[1].content)
        self.assertEqual("call-2", messages.items[1].tool_call_id)
