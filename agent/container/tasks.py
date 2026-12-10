"""后台任务 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.tasks import BackgroundTaskPort
from agent.core.infrastructure.metatools.shell import BackgroundTaskManager


class TasksProvider(Provider):
    """提供按会话托管后台子进程的任务管理器。"""

    @provide(scope=Scope.APP)
    def provide_background_tasks(
        self,
        bus: AgentMessageBusPort,
    ) -> BackgroundTaskPort:
        return BackgroundTaskManager(bus=bus)


__all__ = ["TasksProvider"]