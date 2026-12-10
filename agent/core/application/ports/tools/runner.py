"""单次工具调用的执行器端口（纯抽象 Protocol）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from agent.core.domain.interruption import SuspendedItem
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.tools import AgentTool, ToolResult


class ToolRunner(Protocol):
    """包裹单次工具调用的执行器端口（返回执行结果，或需用户确认的挂起项）。"""

    async def run(
        self,
        *,
        session_id: str,
        call: ToolCall,
        tool: AgentTool,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resolution: Mapping[str, object] | None = None,
    ) -> ToolResult | SuspendedItem: ...


__all__ = ["ToolRunner"]
