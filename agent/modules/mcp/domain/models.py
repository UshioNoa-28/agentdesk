"""MCP 领域元数据值对象。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class McpMetadata:
    """MCP Server 的领域元数据值对象（对应路由层可见的 Server 身份与描述）。"""

    name: str
    description: str


@dataclass(frozen=True, slots=True)
class McpToolSummary:
    """MCP 工具目录里的一条 L1 条目。"""

    name: str
    description: str | None


@dataclass(frozen=True, slots=True)
class McpToolListing:
    """一次 MCP 目录查询的结果。"""

    total: int
    matched: bool
    tools: tuple[McpToolSummary, ...]


__all__ = ["McpMetadata", "McpToolListing", "McpToolSummary"]
