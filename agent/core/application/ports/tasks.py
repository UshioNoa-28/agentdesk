"""后台任务管理端口。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent.core.domain.tools import ProcessSpawner


@runtime_checkable
class BackgroundTaskPort(Protocol):
    """按 ``(session_id, name)`` 管理后台执行的任务。"""

    async def create(
        self,
        *,
        session_id: str,
        name: str,
        command: str,
        spawner: ProcessSpawner,
    ) -> None:
        """启动后台任务；同名活动任务存在时抛 ``BackgroundTaskConflict``。"""

        ...

    async def cancel(self, *, session_id: str, name: str) -> bool:
        """取消并回收指定任务；不存在时返回 ``False``。"""

        ...

    async def active_names(self, session_id: str) -> tuple[str, ...]:
        """返回该会话下仍在运行的任务名。"""

        ...

    async def stop(self) -> None:
        """终止并回收所有在途任务（停机时调用）。"""

        ...


__all__ = ["BackgroundTaskPort"]
