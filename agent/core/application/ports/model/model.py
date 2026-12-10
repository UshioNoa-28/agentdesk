"""Agent 与模型通信的端口协议。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from agent.core.domain.model_messages import ModelCallPurpose, ModelMessage, ModelTurn
from agent.core.domain.tools import ToolMetadata


class AgentModelPort(Protocol):
    """Agent 调用模型的本地端口；``purpose`` 供 langgraph 流式筛选。"""

    async def ainvoke(
        self,
        *,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolMetadata] = (),
        tool_choice: str | None = None,
        max_output_tokens: int | None = None,
        purpose: ModelCallPurpose = ModelCallPurpose.CHAT,
    ) -> ModelTurn: ...


__all__ = ["AgentModelPort"]
