"""Hook 模块只读元数据端口。"""

from __future__ import annotations

from typing import Protocol

from agent.core.domain.hooks import NamedMetadata


class MetadataSourcePort(Protocol):
    """提供模块只读元数据的窄端口。"""

    def metadata(self) -> tuple[NamedMetadata, ...]: ...


__all__ = ["MetadataSourcePort"]
