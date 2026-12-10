"""核心内置 Hook 贡献者。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.hooks.bus import HookBus, HookContributor
from agent.core.application.services.message_service import MessageService
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
)
from agent.core.domain.messages import MessageKind
from agent.core.domain.model_messages import ModelMessage, ModelUsage


class MessagePersistenceHook(HookContributor):
    """在 ``after_model`` 与 ``after_tool`` 阶段原样落库模型回复与工具结果。"""

    def __init__(
        self,
        message_service: MessageService,
        *,
        priority: int = 200,
    ) -> None:
        self._messages = message_service
        self._priority = priority

    def register(self, bus: HookBus) -> None:
        bus.after_model(
            self._on_after_model,
            priority=self._priority,
            name="builtin.persistence.after_model",
        )
        bus.after_tool(
            self._on_after_tool,
            priority=self._priority,
            name="builtin.persistence.after_tool",
        )

    async def _on_after_model(self, context: AfterModelHookContext) -> None:
        if not context.session_id.strip():
            return
        await self._messages.add(
            session_id=context.session_id,
            message=context.assistant_message,
            metadata=_assistant_metadata(
                has_tool_calls=bool(context.pending_tool_calls),
                usage=context.usage,
            ),
        )

    async def _on_after_tool(self, context: AfterToolHookContext) -> None:
        if not context.session_id.strip():
            return
        await self._messages.add(
            session_id=context.session_id,
            message=ModelMessage.tool(
                name=context.call.name,
                tool_call_id=context.call.id,
                content=context.result.content,
            ),
            metadata={"kind": context.result.kind},
        )


def _assistant_metadata(
    *,
    has_tool_calls: bool,
    usage: ModelUsage | None,
) -> Mapping[str, object]:
    metadata: dict[str, object] = {
        "kind": (
            MessageKind.ASSISTANT_TOOL_CALL
            if has_tool_calls
            else MessageKind.ASSISTANT_ANSWER
        )
    }
    if usage is not None:
        usage_dict: dict[str, int] = {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        }
        if usage.cached_input_tokens is not None:
            usage_dict["cached_input_tokens"] = usage.cached_input_tokens
        if usage.reasoning_tokens is not None:
            usage_dict["reasoning_tokens"] = usage.reasoning_tokens
        metadata["usage"] = usage_dict
    return metadata


__all__ = ["MessagePersistenceHook"]
