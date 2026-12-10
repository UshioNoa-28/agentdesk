"""固定 ``list_subagents`` Meta Tool。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.services.session_service import SessionService
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ok_result,
)

LIST_SUBAGENTS_DEFINITION = ToolMetadata(
    name="list_subagents",
    description=(
        "List all subagents defined for this session, each with its name, "
        "session id, allowed tools, and live runtime status "
        "(running / queued / suspended / idle / error; 'idle' also means not currently executing)."
    ),
    parameters={
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
)


class ListSubagentsTool(AgentTool):
    """列出当前主会话下全部子智能体（含运行态状态）的 Meta Tool。"""

    def __init__(
        self,
        *,
        session_service: SessionService,
        bus: AgentMessageBusPort,
        definition: ToolMetadata = LIST_SUBAGENTS_DEFINITION,
    ) -> None:
        self._session_service = session_service
        self._bus = bus
        self._definition = definition

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolResult:
        del arguments
        prefix = f"{context.caller_session_id}_subagent_"
        subagents_data = [
            {
                "name": sub.title.removeprefix(prefix),
                "description": "",
                "session_id": sub.id,
                "allowed_tools": list(sub.allowed_tools),
                "status": self._bus.get_status(sub.id).value,
            }
            for sub in await self._session_service.list_by_main_session(
                context.caller_session_id
            )
        ]
        return ok_result(
            {
                "total": len(subagents_data),
                "subagents": subagents_data,
            }
        )


__all__ = ["LIST_SUBAGENTS_DEFINITION", "ListSubagentsTool"]
