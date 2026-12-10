"""固定 ``execute_mcp`` Meta Tool。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.domain.messages import MessageKind
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
)
from agent.modules.mcp.application.ports import McpRegistryPort

EXECUTE_MCP_DEFINITION = ToolMetadata(
    name="execute_mcp",
    description=(
        "Execute one remote tool on a configured MCP server. Use the exact mcp and "
        "tool names from load_mcp; do not invent or flatten names. The "
        "arguments object must follow the loaded input schema. The registry "
        "validates the server connection and remote tool before execution."
    ),
    parameters={
        "type": "object",
        "properties": {
            "mcp": {
                "type": "string",
                "pattern": "\\S",
                "description": "Configured MCP server id.",
            },
            "tool": {
                "type": "string",
                "pattern": "\\S",
                "description": "Exact remote MCP tool name from load_mcp.",
            },
            "arguments": {
                "type": "object",
                "description": "Arguments matching the remote tool input schema.",
                "additionalProperties": True,
            },
        },
        "required": ["mcp", "tool", "arguments"],
        "additionalProperties": False,
    },
)


class ExecuteMcpTool(AgentTool):
    """使用 MCP ID、远程工具名和参数执行一个 MCP 工具。"""

    def __init__(
        self,
        registry: McpRegistryPort,
        definition: ToolMetadata = EXECUTE_MCP_DEFINITION,
    ) -> None:
        self._registry = registry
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
        """把固定入口参数交给 Registry 校验并调用远程工具。"""

        mcp = str(arguments["mcp"]).strip()
        tool = str(arguments["tool"]).strip()
        remote_arguments = dict(arguments["arguments"])  # type: ignore[arg-type]

        try:
            result = await self._registry.execute_tool(
                mcp=mcp,
                tool=tool,
                arguments=remote_arguments,
            )
            return ToolResult(
                content=result.content,
                kind=MessageKind.TOOL_RESULT,
            )
        except Exception as exc:
            return error_result("execute_mcp_failed", str(exc))


__all__ = ["EXECUTE_MCP_DEFINITION", "ExecuteMcpTool"]
