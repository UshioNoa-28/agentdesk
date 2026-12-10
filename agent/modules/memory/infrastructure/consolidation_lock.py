"""整理轮的多资源锁：锁身份直接派生自被保护的记忆根。

会话驾驶权沿用可配置的 ``session_lock_dir``；记忆整理不能——user 层记忆
被所有工作区共享，锁若放在启动目录派生的地方，两个 cwd 不同的整理者会
各抢各的锁，跨工作区共写同一份笔记和索引。这里锁文件钉在
``<memory_root>/.locks/consolidation.lock``：资源共享到哪里，锁就争用到哪里。

取得顺序按规范化后的根路径排序、去重，固定顺序取得、逆序释放；任何一把
冲突都先回滚已取得的再抛 ``LockBusyError``，不留部分持有。底层复用
``FileLockService`` 的 flock 语义，锁目录（含 ``.locks/``）在真正 checkout
时才创建——记忆关闭的组合根不会多出空目录。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from agent.core.infrastructure.lock_service import FileLockService
from agent.exceptions import LockBusyError
from agent.modules.memory.application.ports import MemoryConsolidationLockPort

LOCK_DIR_NAME = ".locks"
_LOCK_KEY = "consolidation"


class MemoryConsolidationLock(MemoryConsolidationLockPort):
    """一批记忆根目录的组合锁；本实例已持有时重复 ``checkout`` 同样算占用。"""

    def __init__(self, roots: Iterable[Path]) -> None:
        normalized = {root.expanduser().resolve(strict=False) for root in roots}
        if not normalized:
            raise ValueError("memory consolidation lock requires at least one root")
        self._roots = tuple(sorted(normalized))
        self._held: list[tuple[FileLockService, str]] = []

    def checkout(self) -> None:
        if self._held:
            raise LockBusyError(str(self._roots[0]))
        acquired: list[tuple[FileLockService, str]] = []
        try:
            for root in self._roots:
                service = FileLockService(root / LOCK_DIR_NAME)
                service.checkout(_LOCK_KEY)
                acquired.append((service, _LOCK_KEY))
        except LockBusyError:
            for service, key in reversed(acquired):
                service.release(key)
            raise
        self._held = acquired

    def release(self) -> None:
        held, self._held = self._held, []
        for service, key in reversed(held):
            service.release(key)


__all__ = ["LOCK_DIR_NAME", "MemoryConsolidationLock"]
