"""两层长期记忆的落盘原语：层级目录与一记录一文件的无锁收件箱（Maildir 语义）。

主 agent 只往 ``<layer>/inbox/`` 写入独立的待整理记录文件，永远不碰笔记和索引：
每条 ``remember`` / ``forget`` 生成唯一 ``record_id``，经 ``atomic_write``（先写
隐藏临时文件再 ``os.replace``）落盘为 ``<record_id>.md``；后台整理者消化成功后
直接 ``unlink`` 对应的记录文件。写与删互不碰同一个文件，因此同进程并发与跨工作区
多进程都天然无锁、不会发生丢失更新或读到半截文件。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from agent.core.infrastructure.project_settings import AGENTDESK_DIR_NAME, atomic_write
from agent.modules.memory.application.ports import MemoryStorePort
from agent.modules.memory.domain.models import (
    MemoryLayer,
    MemoryOperation,
    MemoryWriteError,
    PendingRecord,
)

MEMORY_DIR_NAME = ".memory"
INBOX_DIR_NAME = "inbox"
MAX_RECORD_CHARS = 2_000

# 每条记录文件的单行格式：- <ISO时间> <remember|forget> <session_id> <内容>
_RECORD_LINE = re.compile(
    r"^- (?P<at>\S+) (?P<op>remember|forget) (?P<session_id>\S+) (?P<content>.*)$"
)


class MemoryStore(MemoryStorePort):
    """定位两层记忆目录，并把每条待整理记录原子写入独立文件。"""

    def __init__(
        self,
        *,
        start: Path,
        home: Path | None = None,
        enabled: bool = False,
    ) -> None:
        workspace = start.expanduser().resolve(strict=False)
        home_dir = (Path.home() if home is None else home).expanduser().resolve(strict=False)
        self._enabled = enabled
        self._roots = {
            MemoryLayer.USER: home_dir / AGENTDESK_DIR_NAME / MEMORY_DIR_NAME,
            MemoryLayer.PROJECT: workspace / AGENTDESK_DIR_NAME / MEMORY_DIR_NAME,
        }

    @property
    def enabled(self) -> bool:
        """长期记忆是否开启 关闭时记录类操作一律拒绝"""

        return self._enabled

    def layer_root(self, layer: MemoryLayer) -> Path:
        """某一层记忆的根目录 user 或者 project"""

        return self._roots[layer]

    def inbox_dir(self, layer: MemoryLayer) -> Path:
        """某层的待整理收件箱目录；目录可能尚不存在。"""

        return self.layer_root(layer) / INBOX_DIR_NAME

    def record_path(self, layer: MemoryLayer, record_id: str) -> Path:
        """某层单条待整理记录的文件路径。"""

        return self.inbox_dir(layer) / f"{record_id}.md"

    def record(
        self,
        operation: MemoryOperation,
        content: str,
        *,
        session_id: str,
        layer: MemoryLayer,
    ) -> PendingRecord:
        """校验并原子写入一条独立的待整理记录文件；返回落盘后的记录本身。"""

        text = " ".join(content.split())
        if not text:
            raise MemoryWriteError("content must not be empty")
        if len(text) > MAX_RECORD_CHARS:
            raise MemoryWriteError(
                f"content exceeds the {MAX_RECORD_CHARS}-character per-record limit; "
                "split it into separate records"
            )
        normalized_session = session_id.strip()
        if not normalized_session or any(ch.isspace() for ch in normalized_session):
            raise MemoryWriteError("session_id must be a non-empty token without whitespace")

        created_at = datetime.now(UTC)
        record_id = f"{created_at.strftime('%Y%m%dT%H%M%S_%fZ')}_{uuid4().hex[:8]}"
        pending = PendingRecord(
            operation=operation,
            content=text,
            session_id=normalized_session,
            created_at=created_at,
            record_id=record_id,
        )
        path = self.record_path(layer, record_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, f"{_line(pending)}\n")
        return pending

    def discard_pending(
        self,
        layer: MemoryLayer,
        records: Sequence[PendingRecord],
    ) -> None:
        """直接删除已整理记录对应的独立文件；不触碰并发写入的其他记录文件。"""

        for pending in records:
            record_id = pending.record_id
            if not record_id or "/" in record_id or "\\" in record_id:
                continue
            self.record_path(layer, record_id).unlink(missing_ok=True)

    def pending_records(self, layer: MemoryLayer) -> tuple[PendingRecord, ...]:
        """读出某层全部待整理记录（跨 session），按写入时间排序。"""

        records: list[PendingRecord] = []
        inbox = self.inbox_dir(layer)
        for path in sorted(inbox.glob("*.md")) if inbox.is_dir() else []:
            try:
                raw = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                continue
            lines = [line for line in raw.splitlines() if line.strip()]
            if len(lines) != 1:
                raise MemoryWriteError(
                    f"pending record file must contain exactly one entry line: {path.name}"
                )
            match = _RECORD_LINE.fullmatch(lines[0])
            if match is None:
                raise MemoryWriteError(
                    f"pending record line does not match the entry format: {lines[0]!r}"
                )
            records.append(
                PendingRecord(
                    operation=MemoryOperation(match["op"]),
                    content=match["content"],
                    session_id=match["session_id"],
                    created_at=datetime.fromisoformat(match["at"]),
                    record_id=path.stem,
                )
            )
        return tuple(sorted(records, key=lambda item: (item.created_at, item.record_id)))


def _line(pending: PendingRecord) -> str:
    """一条记录在文件中的单行表示（不含换行）；写与读共用，格式不会分叉。"""

    return (
        f"- {pending.created_at.isoformat()} {pending.operation.value} "
        f"{pending.session_id} {pending.content}"
    )


__all__ = ["INBOX_DIR_NAME", "MAX_RECORD_CHARS", "MEMORY_DIR_NAME", "MemoryStore"]
