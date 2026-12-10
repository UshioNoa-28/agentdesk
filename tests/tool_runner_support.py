"""测试专用直通 ToolRunner：不引入沙箱审批，仅供非权限类单测使用。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.ports.tools import ToolRunner
from agent.core.domain.interruption import SuspendedItem
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.tools import AgentTool, ToolContext, ToolResult, invoke_tool_safely


class DirectTestToolRunner(ToolRunner):
    """直接调用工具的测试替身（位于 tests/，不污染生产 ports/）。"""

    async def run(
        self,
        *,
        session_id: str,
        call: ToolCall,
        tool: AgentTool,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resolution: Mapping[str, object] | None = None,
    ) -> ToolResult | SuspendedItem:
        del main_session_id, is_subagent
        outcome = await invoke_tool_safely(
            tool,
            call.arguments,
            context=ToolContext(caller_session_id=session_id, resolution=resolution),
        )
        if isinstance(outcome, ToolResult):
            return outcome
        return SuspendedItem(call=call, request=outcome)


__all__ = ["DirectTestToolRunner"]
