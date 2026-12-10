"""文件式长期记忆的存储端口。

写入端（``remember`` / ``forget``）只需要"追加一条待整理记录"；后台整理者
才需要读日志和改笔记。笔记这一面单独成端口：主 Agent 的工具永远拿不到它，
隔离靠"谁的构造参数里出现 ``MemoryNoteBookPort``"就能一眼看穿。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from agent.modules.memory.domain.models import (
    MemoryLayer,
    MemoryNote,
    MemoryNoteEntry,
    MemoryOperation,
    PendingRecord,
)


class MemoryPromptPort(Protocol):
    """记忆整理者的作业手册与收尾指令，供 ``MemoryConsolidator`` 使用。"""

    def build_memory_system_prompt(self, layer_sections: str) -> str: ...

    def build_memory_request(self) -> str: ...


class MemoryStorePort(Protocol):
    """两层记忆目录与按记录独立落盘的待整理收件箱读写入口。"""

    @property
    def enabled(self) -> bool:
        """长期记忆是否开启；关闭时记录类操作一律拒绝。"""
        ...

    def layer_root(self, layer: MemoryLayer) -> Path:
        """某一层记忆的根目录（笔记与索引都在其下）。"""
        ...

    def inbox_dir(self, layer: MemoryLayer) -> Path:
        """某层的待整理收件箱目录；目录可能尚不存在。"""
        ...

    def pending_records(self, layer: MemoryLayer) -> tuple[PendingRecord, ...]:
        """某层全部尚未整理的记录（跨 session），按写入时间排序。"""
        ...

    def discard_pending(
        self,
        layer: MemoryLayer,
        records: Sequence[PendingRecord],
    ) -> None:
        """删除整理成功的记录文件；期间新写入的其他记录文件不受影响。"""
        ...

    def record(
        self,
        operation: MemoryOperation,
        content: str,
        *,
        session_id: str,
        layer: MemoryLayer,
    ) -> PendingRecord:
        """校验并原子写入一条独立的待整理记录；非法输入抛 ``MemoryWriteError``。"""
        ...


class MemoryNoteBookPort(Protocol):
    """笔记与 ``MEMORY.md`` 索引的唯一写入口。

    索引每行只存三样：标题、时间、描述。标题即身份——正文文件与索引同级，
    就叫 ``<标题>.md``，没有单独的 id。实现者负责索引行的序列化与落盘顺序；
    调用方只提供标题、描述和正文，拿不到"手写索引"这个面。找不到笔记抛
    ``MemoryNotFound``，输入不合规或落盘失败抛 ``MemoryWriteError``。
    """

    def list_entries(self, layer: MemoryLayer) -> tuple[MemoryNoteEntry, ...]:
        """某层的全部索引条目，顺序即索引里的书写顺序。"""
        ...

    def read_note(self, layer: MemoryLayer, title: str) -> MemoryNote:
        """按标题读一条笔记（条目 + 正文）。"""
        ...

    def write_note(
        self,
        layer: MemoryLayer,
        *,
        title: str,
        description: str,
        body: str,
    ) -> MemoryNote:
        """新建一条笔记并把它追加进索引；标题即文件名。"""
        ...

    def update_note(
        self,
        layer: MemoryLayer,
        title: str,
        *,
        description: str | None = None,
        body: str | None = None,
    ) -> MemoryNote:
        """按标题改一条笔记；未给出的字段保持不变，时间戳刷新。"""
        ...

    def delete_note(self, layer: MemoryLayer, title: str) -> None:
        """按标题从索引摘除并删掉正文文件。"""
        ...


class MemoryConsolidationLockPort(Protocol):
    """整理轮的批量资源锁：一次取得本轮实际涉及的全部记忆根，整轮持有。

    锁身份直接来自被保护的记忆根目录，不来自可配置的锁目录：user 层被
    多个工作区共享，只有"跟着资源走"才能让不同 cwd 下起跑的整理者争用
    同一把锁。与实现细节（文件锁/数据库锁）无关，实现者负责固定顺序
    取得、逆序释放和部分失败回滚。
    """

    def checkout(self) -> None:
        """非阻塞取得全部记忆根锁；任何冲突抛 ``LockBusyError`` 且不留部分持有。

        已被本实例持有时同样算占用中，语义与按 key 的 ``FileLockService`` 一致。
        """
        ...

    def release(self) -> None:
        """释放本实例本次持有的锁；重复调用无副作用。"""
        ...


__all__ = [
    "MemoryConsolidationLockPort",
    "MemoryNoteBookPort",
    "MemoryPromptPort",
    "MemoryStorePort",
]
