"""Agent 工作流执行端口协议。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from agent.core.application.ports.runtime.stream import StreamCallback
from agent.core.domain.interruption import ResumeContext
from agent.core.domain.model_messages import ModelMessage
from agent.core.domain.tools import AgentTool


class AgentWorkflow(Protocol):
    """Agent 工作流端口，不暴露 LangGraph 内部细节。"""

    async def ainvoke(
        self,
        *,
        messages: list[ModelMessage],
        tools: Sequence[AgentTool],
        caller_session_id: str | None = None,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resume_context: ResumeContext | None = None,
    ) -> dict[str, object]:
        """非流式运行工作流；传入 ``resume_context`` 时从 ``execute_tools`` 恢复。"""

        ...

    async def astream(
        self,
        *,
        messages: list[ModelMessage],
        tools: Sequence[AgentTool],
        caller_session_id: str | None = None,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resume_context: ResumeContext | None = None,
        on_event: StreamCallback,
    ) -> dict[str, object]:
        """流式运行工作流；产出文本增量与工具事件时同步调用 ``on_event``。"""

        ...


__all__ = ["AgentWorkflow"]
