"""按 key 管理的 ``flock`` 锁服务。

端侧允许多开应用，但同一 key 同一时刻只允许一个持有者：会话驾驶权按
``session_id`` 签出，长期记忆的整轮消化按固定 key 签出。句柄（open fd）由
服务自持，存活到按同一 key ``release``：

- 进程退出（含崩溃）由内核自动释放 flock，不存在需要心跳/租约回收的
  僵尸持锁者；
- 非阻塞签出，失败立即抛 ``LockBusyError``，由使用方决定翻译（入口 409、
  整理跳过本轮）；
- 锁文件按 key 惰性创建于 ``lock_dir``；key 由系统生成（session id、固定
  常量），不当作外部输入校验。
"""

from __future__ import annotations

import fcntl
import threading
from pathlib import Path

from agent.exceptions import LockBusyError


class FileLockService:
    """per-key advisory ``flock``；跨进程互斥，按 key 交权。"""

    def __init__(self, lock_dir: Path | str) -> None:
        directory = Path(lock_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self._directory = directory
        self._held: dict[str, _FlockHandle] = {}
        self._held_lock = threading.Lock()

    def checkout(self, key: str) -> None:
        """非阻塞签出 key 的独占权。

        Raises:
            LockBusyError: 已被占用，包括本进程其他持有者。
        """

        with self._held_lock:
            if key in self._held:
                raise LockBusyError(key)
            handle = _FlockHandle.acquire(self._directory / f"{key}.lock")
            if handle is None:
                raise LockBusyError(key)
            self._held[key] = handle

    def release(self, key: str) -> None:
        with self._held_lock:
            handle = self._held.pop(key, None)
        if handle is not None:
            handle.close()


class _FlockHandle:
    """一次签出的内核锁；close 前锁随 fd 存活。"""

    def __init__(self, handle) -> None:
        self._handle = handle

    @classmethod
    def acquire(cls, path: Path) -> _FlockHandle | None:
        """非阻塞抢锁；已被占用返回 ``None``（fd 就地关闭，不留半开句柄）。"""

        handle = path.open("a+b")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
        return cls(handle)

    def close(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self._handle.close()
        self._handle = None


__all__ = ["FileLockService"]
