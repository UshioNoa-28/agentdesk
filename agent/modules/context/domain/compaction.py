"""会话上下文压缩结果领域值对象。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CompactResult:
    """会话上下文压缩结果。"""

    session_id: str
    status: str  # "compacted" | "noop"
    kind: str | None = None  # "cold" | "summary" | None
    checkpoint_message_id: str | None = None
    estimated_tokens_before: int = 0
    estimated_tokens_after: int = 0
    message: str = ""


__all__ = ["CompactResult"]
