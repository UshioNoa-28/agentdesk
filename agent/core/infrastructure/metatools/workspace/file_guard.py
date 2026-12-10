"""工作区文件并发防线：按会话记录整文件哈希（OCC）与按路径短时互斥锁。

设计约束：
- 快照按 ``(session_id, canonical_path)`` 隔离，记录各会话最近一次读/写看到的整文件哈希。
- 写锁按规范路径索引，仅覆盖 ``edit_file`` 内部「校验哈希 → 替换 → 原子落盘 → 更新快照」
  的毫秒级临界区；锁对象托管在 ``WeakValueDictionary`` 中，无持有者时自动回收。
- ``read_file`` 不抢写锁：``edit_file`` 通过 ``os.replace`` 原子替换 inode，
  读端沿单个已打开 fd 始终看到同一不可变版本。
"""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class FileNotReadError(RuntimeError):
    """当前会话尚未读取过目标文件，拒绝盲改。"""


class FileModifiedExternallyError(RuntimeError):
    """目标文件自当前会话上次读取/写入后已在磁盘上发生变化。"""


class _PathLock:
    """支持弱引用的路径互斥锁包装（原生 ``_thread.lock`` 不支持弱引用）。"""

    __slots__ = ("__weakref__", "lock")

    def __init__(self) -> None:
        self.lock = threading.Lock()


def hash_text(text: str) -> str:
    """计算文本内容的 SHA-256 十六进制摘要。"""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_file_key(path: Path) -> str:
    """规范化为目标目录项的真实路径键。

    仅解析父目录以消除目录级符号链接别名，保留末段文件名本身，
    与 ``os.replace`` 替换目录项而非跟随末段符号链接的语义保持一致。
    """

    return (path.parent.resolve(strict=False) / path.name).as_posix()


class WorkspaceFileGuard:
    """进程内工作区文件读写协调器：提供路径短锁与按会话哈希快照。"""

    def __init__(self) -> None:
        self._meta_lock = threading.Lock()
        self._path_locks: weakref.WeakValueDictionary[str, _PathLock] = (
            weakref.WeakValueDictionary()
        )
        self._snapshots: dict[tuple[str, str], str] = {}

    @contextmanager
    def lock_path(self, path: Path) -> Iterator[None]:
        """获取指定路径的短时独占锁；退出上下文即释放，无持有者时自动回收。"""

        key = canonical_file_key(path)
        with self._meta_lock:
            holder = self._path_locks.get(key)
            if holder is None:
                holder = _PathLock()
                self._path_locks[key] = holder
        with holder.lock:
            yield

    def record_read(self, *, session_id: str, path: Path, content_hash: str) -> None:
        """登记某会话最新读到的整文件哈希。"""

        self._record(session_id=session_id, path=path, content_hash=content_hash)

    def record_write(self, *, session_id: str, path: Path, content_hash: str) -> None:
        """更新当前写入会话的整文件哈希，不影响其他会话已持有的旧快照。"""

        self._record(session_id=session_id, path=path, content_hash=content_hash)

    def expected_hash(self, *, session_id: str, path: Path) -> str | None:
        """返回该会话记录的期望文件哈希；未读过时返回 ``None``。"""

        sid = session_id.strip()
        if not sid:
            return None
        key = canonical_file_key(path)
        with self._meta_lock:
            return self._snapshots.get((sid, key))

    def _record(self, *, session_id: str, path: Path, content_hash: str) -> None:
        sid = session_id.strip()
        if not sid:
            return
        key = canonical_file_key(path)
        with self._meta_lock:
            self._snapshots[(sid, key)] = content_hash


__all__ = [
    "FileModifiedExternallyError",
    "FileNotReadError",
    "WorkspaceFileGuard",
    "canonical_file_key",
    "hash_text",
]
