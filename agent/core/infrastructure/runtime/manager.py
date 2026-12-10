"""本地多智能体运行时管理器（纯 asyncio 实现）。

按 ``session_id`` 懒创建并维护 :class:`RoutedAgent` 实例，对上提供
``send_message``（主控 RPC）、``resume``（挂起恢复）、``list_suspensions``、
``cancel``（控制面取消）与 ``stop``，并向 :class:`AsyncMessageBus` 注册路由回调
以承接工具、子代理异步恢复与后台任务的异步投递。
"""

from __future__ import annotations

import logging
from collections.abc import Coroutine, Mapping
from typing import Any

from agent.core.application.ports.model import AgentWorkflow
from agent.core.application.ports.runtime import AgentRuntimePort
from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.runtime.stream import AgentStreamHubPort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.interruption import Suspension, SuspensionStatus
from agent.core.domain.multi_agent import (
    MAIN_AGENT_NAME,
    AgentMessage,
    AgentStatus,
    Answered,
    AskOutcome,
    CancelMessage,
    Queued,
    ResumeMessage,
    Suspended,
)
from agent.core.infrastructure.runtime.message_bus import AsyncMessageBus
from agent.core.infrastructure.runtime.routed_agent import RoutedAgent
from agent.exceptions import (
    AgentInternalError,
    SuspensionExpiredError,
    SuspensionNotFoundError,
)

logger = logging.getLogger(__name__)


class AgentRuntimeManager(AgentRuntimePort):
    """管理本进程内所有 ``RoutedAgent`` 实例，负责外部前门路由与停机排空。"""

    def __init__(
        self,
        *,
        session_service: SessionService,
        message_service: MessageService,
        graph: AgentWorkflow,
        meta_tools: MetaToolRegistryPort,
        bus: AgentMessageBusPort | None = None,
        stream_hub: AgentStreamHubPort | None = None,
    ) -> None:
        self._session_service = session_service
        self._message_service = message_service
        self._graph = graph
        self._meta_tools = meta_tools
        self._bus: AgentMessageBusPort = bus or AsyncMessageBus()
        self._stream_hub = stream_hub
        self._agents: dict[str, RoutedAgent] = {}
        self._running = False

        self._bus.register_handlers(
            on_dispatch=self._prepare_dispatch,
            on_cancel=self._prepare_cancel,
            on_resume=self._prepare_resume,
            on_status=self.get_status,
        )

    @property
    def is_running(self) -> bool:
        """运行时是否处于活动状态（有在途或已激活）。"""

        return self._running

    def get_status(self, session_id: str) -> AgentStatus:
        """只读返回指定会话当前运行态（未实例化时返回 ``IDLE``）。"""

        agent = self._agents.get(session_id)
        return agent.status if agent is not None else AgentStatus.IDLE

    def _get_or_create(self, session_id: str) -> RoutedAgent:
        agent = self._agents.get(session_id)
        if agent is None:
            agent = RoutedAgent(
                session_id=session_id,
                session_service=self._session_service,
                message_service=self._message_service,
                bus=self._bus,
                graph=self._graph,
                meta_tools=self._meta_tools,
                stream_hub=self._stream_hub,
            )
            self._agents[session_id] = agent
        return agent

    async def stop(self) -> None:
        """等待 MessageBus 托管的全部后台任务完成后停机。"""

        await self._bus.stop()
        self._running = False

    async def send_message(self, message: AgentMessage) -> AskOutcome:
        """外部 ask 前门：RPC 驱动主会话并返回本轮结果。"""

        self._running = True
        logger.info(
            "[MultiAgent] Dispatching RPC message from '%s' to '%s' (session: %s)",
            message.sender,
            MAIN_AGENT_NAME,
            message.session_id,
        )
        agent = self._get_or_create(message.session_id)
        reply = await agent.handle_message(message, is_rpc=True)

        if not isinstance(reply, (Answered, Queued, Suspended)):
            raise AgentInternalError(
                f"Agent '{MAIN_AGENT_NAME}' did not return a turn outcome "
                f"(received: {type(reply).__name__}).",
                details={"session_id": message.session_id},
            )
        return reply

    async def resume(
        self,
        *,
        suspend_id: str,
        responses: Mapping[str, Mapping[str, object]],
        sender: str = "user",
    ) -> AskOutcome:
        """凭 ``suspend_id`` 与答复恢复挂起会话（主控同步等待结果，子代理后台异步唤醒）。"""

        normalized_id = suspend_id.strip()
        normalized_sender = sender.strip()
        if not normalized_id:
            raise DomainValidationError("suspend_id is required and cannot be empty.")
        if not normalized_sender:
            raise DomainValidationError("sender is required and cannot be empty.")

        self._running = True
        suspension = await self._session_service.get_suspension(normalized_id)
        if suspension is None:
            raise SuspensionNotFoundError(normalized_id)

        if suspension.session_id == suspension.notify_session_id:
            agent = self._get_or_create(suspension.session_id)
            reply = await agent.handle_resume(
                suspend_id=normalized_id,
                responses=responses,
                is_rpc=True,
            )
            if not isinstance(reply, (Answered, Queued, Suspended)):
                raise AgentInternalError(
                    f"Agent '{MAIN_AGENT_NAME}' did not return a turn outcome on resume "
                    f"(received: {type(reply).__name__}).",
                    details={"session_id": suspension.session_id, "suspend_id": normalized_id},
                )
            return reply

        # 子代理挂起：同步预校验状态与入参，再投递到 MessageBus 后台异步恢复，避免阻塞主会话。
        if suspension.status is not SuspensionStatus.SUSPENDED:
            raise SuspensionExpiredError(normalized_id, reason="already_consumed")
        suspension.build_resolutions(responses)
        await self._bus.resume(
            ResumeMessage(
                suspend_id=normalized_id,
                session_id=suspension.session_id,
                responses=responses,
                sender=normalized_sender,
            )
        )
        return Queued(session_id=suspension.session_id)

    async def list_suspensions(self, session_id: str) -> list[Suspension]:
        """查询归属指定主会话（含其子代理）的活跃挂起记录。"""

        normalized = session_id.strip()
        if not normalized:
            raise DomainValidationError("session_id is required and cannot be empty.")
        return await self._session_service.list_suspensions(normalized)

    async def cancel(self, message: CancelMessage) -> None:
        """控制面取消（fire-and-forget）：交由 MessageBus 触发目标会话中断与级联。"""

        self._running = True
        await self._bus.cancel(message)

    async def _prepare_dispatch(self, message: AgentMessage) -> Coroutine[Any, Any, Any]:
        """MessageBus 仅返回 agent.handle_message coro 不直接await 由 message bus统一调度"""

        if message.recipient == MAIN_AGENT_NAME:
            agent = self._get_or_create(message.session_id)
            return agent.handle_message(message, is_rpc=False)

        subagent_session_id = await self._resolve_subagent_session(
            name=message.recipient,
            owner_session_id=message.session_id,
        )
        logger.info(
            "[MultiAgent] Dispatched task from '%s' to '%s' (subagent session: %s)",
            message.sender,
            message.recipient,
            subagent_session_id,
        )
        agent = self._get_or_create(subagent_session_id)
        return agent.handle_message(message, is_rpc=False)

    def _prepare_cancel(self, message: CancelMessage) -> Coroutine[Any, Any, Any]:
        """MessageBus 取消路由回调：定位目标 Actor 并返回取消协程。"""

        logger.info(
            "[MultiAgent] Cancel requested by '%s' for session %s",
            message.sender,
            message.session_id,
        )
        agent = self._get_or_create(message.session_id)
        return agent.handle_cancel()

    def _prepare_resume(self, message: ResumeMessage) -> Coroutine[Any, Any, Any]:
        """MessageBus 恢复路由回调：定位目标子代理 Actor 并异步恢复执行。"""

        logger.info(
            "[MultiAgent] Async resume requested by '%s' for session %s (suspend_id: %s)",
            message.sender,
            message.session_id,
            message.suspend_id,
        )
        agent = self._get_or_create(message.session_id)
        return agent.handle_resume(
            suspend_id=message.suspend_id,
            responses=message.responses,
            is_rpc=False,
        )

    async def _resolve_subagent_session(self, *, name: str, owner_session_id: str) -> str:
        """按裸名解析子智能体会话 ID；子会话标题格式为 ``{主会话id}_subagent_{name}``。"""

        sub_sessions = await self._session_service.list_by_main_session(owner_session_id)

        expected_title = f"{owner_session_id}_subagent_{name}"
        for sub in sub_sessions:
            if sub.title == expected_title:
                return sub.id
        available = [
            sub.title.removeprefix(f"{owner_session_id}_subagent_") for sub in sub_sessions
        ]
        raise ValueError(
            f"Subagent '{name}' is not defined for session '{owner_session_id}'. "
            f"Currently available: {available}"
        )


__all__ = ["AgentRuntimeManager"]
