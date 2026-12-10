"""固定 ``load_mcp`` Meta Tool：MCP 工具定义的 L2 详情层。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.domain.messages import MessageKind
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    ok_result,
)
from agent.modules.mcp.application.ports import McpRegistryPort

LOAD_MCP_DEFINITION = ToolMetadata(
    name="load_mcp",
    description=(
        "Load complete definitions of remote MCP tools: exact tool name, description "
        "and JSON input schema, ready to call with execute_mcp. Several tools can be "
        "loaded at once, including tools from different servers. Each entry succeeds "
        "or fails on its own, so one wrong name does not discard the others. Tool "
        "names come from list_mcp; do not invent or flatten them."
    ),
    parameters={
        "type": "object",
        "properties": {
            "tools": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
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
                            "description": "Exact remote tool name from list_mcp.",
                        },
                    },
                    "required": ["mcp", "tool"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["tools"],
        "additionalProperties": False,
    },
)


class LoadMcpTool(AgentTool):
    """按 (server, tool) 批量取完整远程工具定义，逐项独立成败。"""

    def __init__(
        self,
        registry: McpRegistryPort,
        definition: ToolMetadata = LOAD_MCP_DEFINITION,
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
        """逐项向 Registry 取工具定义，失败项只影响自己。"""

        entries: list[dict[str, object]] = []
        loaded = 0
        for item in arguments["tools"]:
            request = dict(item)  # type: ignore[arg-type]
            mcp = str(request["mcp"]).strip()
            tool = str(request["tool"]).strip()
            try:
                definition = self._registry.get_tool(mcp=mcp, tool=tool)
            except ValueError as exc:
                entries.append({"mcp": mcp, "tool": tool, "error": str(exc)})
                continue
            loaded += 1
            entries.append(
                {
                    "mcp": mcp,
                    "tool": tool,
                    "definition": _definition_payload(definition),
                }
            )

        return ok_result(
            {"loaded": loaded, "tools": entries},
            kind=MessageKind.MCP_TOOL_DEFINITION,
        )


def _definition_payload(definition: ToolMetadata) -> dict[str, object]:
    """把供应商无关工具定义转换成模型可读的完整 JSON。"""

    return {
        "name": definition.name,
        "description": definition.description,
        "parameters": dict(definition.parameters),
    }


__all__ = ["LOAD_MCP_DEFINITION", "LoadMcpTool"]
