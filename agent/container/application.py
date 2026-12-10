"""应用服务 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.ports.repositories import UnitOfWorkRunner
from agent.core.application.ports.runtime import AgentRuntimePort
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService


class ApplicationProvider(Provider):
    """提供无状态 APP 级应用服务，数据库交互经 UnitOfWorkRunner 每次开启短事务。"""

    @provide(scope=Scope.APP)
    def provide_session_service(
        self,
        uow_runner: UnitOfWorkRunner,
    ) -> SessionService:
        return SessionService(uow_runner=uow_runner)

    @provide(scope=Scope.APP)
    def provide_message_service(
        self,
        uow_runner: UnitOfWorkRunner,
        session_service: SessionService,
    ) -> MessageService:
        return MessageService(
            uow_runner=uow_runner,
            session_service=session_service,
        )

    @provide(scope=Scope.APP)
    def provide_agent_service(
        self,
        runtime: AgentRuntimePort,
    ) -> AgentService:
        return AgentService(runtime=runtime)


__all__ = ["ApplicationProvider"]
