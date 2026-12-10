"""Hook 总线与默认核心 Hook 装配 Provider（业务模块贡献者通过 collect(HookContributor) 聚合）。"""

from __future__ import annotations

from dishka import Provider, Scope, collect, provide

from agent.core.application.hooks import (
    HookBus,
    HookContributor,
    MessagePersistenceHook,
)
from agent.core.application.services.message_service import MessageService


class HooksProvider(Provider):
    """收集所有 APP 作用域的 HookContributor 并装配到进程级 HookBus。"""

    contributors = collect(HookContributor, scope=Scope.APP)

    @provide(scope=Scope.APP)
    def provide_message_persistence_hook(
        self,
        message_service: MessageService,
    ) -> HookContributor:
        return MessagePersistenceHook(message_service, priority=200)

    @provide(scope=Scope.APP)
    def provide_hook_bus(
        self,
        contributors: list[HookContributor],
    ) -> HookBus:
        bus = HookBus()
        for contributor in contributors:
            contributor.register(bus)
        return bus


__all__ = ["HooksProvider"]
