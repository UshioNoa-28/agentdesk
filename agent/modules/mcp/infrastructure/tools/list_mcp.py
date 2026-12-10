"""固定 ``list_mcp`` Meta Tool：MCP 工具目录的 L1 摘要层。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.domain.messages import MessageKind
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
    ok_result,
)
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.mcp.domain.models import McpToolListing

LIST_MCP_DEFINITION = ToolMetadata(
    name="list_mcp",
    description=(
        "List the tools of one configured MCP server as a compact catalogue of tool "
        "names with short descriptions. Give a query to rank tools by relevance to a "
        "capability, or omit it to see the first page of the catalogue. Results are "
        "not executable definitions: call load_mcp with a name from this list to get "
        "the full input schema, then execute_mcp to run it."
    ),
    parameters={
        "type": "object",
        "properties": {
            "mcp": {
                "type": "string",
                "pattern": "\\S",
                "description": "Configured MCP server id from the routing guide.",
            },
            "query": {
                "type": "string",
                "pattern": "\\S",
                "description": (
                    "Capability or task to rank tools against. Omit to browse the "
                    "catalogue instead."
                ),
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
                "description": "Maximum number of catalogue entries to return.",
            },
        },
        "required": ["mcp"],
        "additionalProperties": False,
    },
)


class ListMcpTool(AgentTool):
    """按相关性或目录顺序给出工具名与截断描述，不返回 schema。"""

    def __init__(
        self,
        registry: McpRegistryPort,
        definition: ToolMetadata = LIST_MCP_DEFINITION,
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
        """查询 MCP 工具目录，返回 L1 摘要与规模。"""

        mcp = str(arguments["mcp"]).strip()
        query = arguments.get("query")
        limit = arguments.get("limit", 8)

        try:
            listing = self._registry.list_tools(
                mcp=mcp,
                query=str(query).strip() if query is not None else None,
                limit=limit,  # type: ignore[arg-type]
            )
        except ValueError as exc:
            return error_result("list_mcp_failed", str(exc))

        return ok_result(
            {
                "mcp": mcp,
                "query": query,
                "total": listing.total,
                "matched": listing.matched,
                "note": _note(listing),
                "tools": [
                    {"name": item.name, "description": item.description} for item in listing.tools
                ],
            },
            kind=MessageKind.MCP_TOOL_DEFINITION,
        )


def _note(listing: McpToolListing) -> str | None:
    """把「相关性落空」的两种后果分开告诉模型，它才知道下一步是翻页还是换词。"""

    if listing.matched:
        return None
    if listing.tools:
        return "no tool matched the query; every tool name of this server is listed"
    return (
        f"no tool matched the query; this server has {listing.total} tools, "
        "retry with different keywords"
    )


__all__ = ["LIST_MCP_DEFINITION", "ListMcpTool"]
