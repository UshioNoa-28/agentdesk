"""后台任务领域错误。"""

from __future__ import annotations


class BackgroundTaskError(RuntimeError):
    """后台任务操作的领域错误基类。"""


class BackgroundTaskConflict(BackgroundTaskError):
    """同一会话下已存在同名活动任务。"""

    def __init__(
        self, session_id: str, name: str, active_names: tuple[str, ...]
    ) -> None:
        super().__init__(f"Background task '{name}' is still running.")
        self.session_id = session_id
        self.name = name
        self.active_names = active_names


__all__ = [
    "BackgroundTaskConflict",
    "BackgroundTaskError",
]
