"""本地多智能体运行时 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.ports.model import AgentWorkflow
from agent.core.application.ports.runtime import AgentRuntimePort
from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.runtime.stream import AgentStreamHubPort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.infrastructure.runtime.manager import AgentRuntimeManager
from agent.core.infrastructure.runtime.message_bus import AsyncMessageBus
from agent.core.infrastructure.runtime.stream_hub import StreamHub


class RuntimeProvider(Provider):
    """提供本地多智能体运行时、异步消息总线及流事件中心。"""

    @provide(scope=Scope.APP)
    def provide_message_bus(self) -> AgentMessageBusPort:
        """提供进程内异步消息总线（统一托管异步投递、取消、恢复与只读状态查询）。"""

        return AsyncMessageBus()

    @provide(scope=Scope.APP)
    def provide_stream_hub(self) -> AgentStreamHubPort:
        """提供进程内流式事件订阅表（session → 同步回调）。"""

        return StreamHub()

    @provide(scope=Scope.APP)
    def provide_agent_runtime(
        self,
        session_service: SessionService,
        message_service: MessageService,
        graph: AgentWorkflow,
        meta_tools: MetaToolRegistryPort,
        bus: AgentMessageBusPort,
        stream_hub: AgentStreamHubPort,
    ) -> AgentRuntimePort:
        """提供基于纯 asyncio 的多智能体消息路由管理器。"""

        return AgentRuntimeManager(
            session_service=session_service,
            message_service=message_service,
            graph=graph,
            meta_tools=meta_tools,
            bus=bus,
            stream_hub=stream_hub,
        )


__all__ = ["RuntimeProvider"]
