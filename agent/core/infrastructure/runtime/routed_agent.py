"""基于纯 asyncio Actor 的统一智能体实现（主控与子代理共用）。

状态机：
- ``IDLE``：接收消息立刻驱动一轮；
- ``RUNNING / QUEUED``：入库并置 ``QUEUED``，本轮结束后自动续跑；
- ``SUSPENDED``：仅允许后台异步回报（``is_rpc=False``）静默入库，拒绝用户新 ``ask``
  （须先 ``handle_resume`` 或 ``handle_cancel``）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from agent.core.application.ports.model import AgentWorkflow
from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.runtime.stream import AgentStreamHubPort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.entities import Session
from agent.core.domain.interruption import ResumeContext, SuspendedItem, Suspension
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage
from agent.core.domain.multi_agent import (
    MAIN_AGENT_NAME,
    AgentMessage,
    AgentStatus,
    Answered,
    AskOutcome,
    CancelMessage,
    Queued,
    Suspended,
)
from agent.core.domain.streaming import (
    AgentStreamEvent,
    RunCancelled,
    RunCompleted,
    RunError,
    RunStarted,
    RunSuspended,
)
from agent.core.infrastructure.model import ModelProviderError
from agent.exceptions import (
    AgentExecutionError,
    AgentInternalError,
    ConflictError,
    SuspensionExpiredError,
)

logger = logging.getLogger(__name__)


def _involves_remote_service(failure: BaseException) -> bool:
    """沿异常因果链判断是否为模型 provider 等上游依赖失败。"""

    current: BaseException | None = failure
    while current is not None:
        if isinstance(current, ModelProviderError):
            return True
        current = current.__cause__
    return False


class RoutedAgent:
    """具备状态机、挂起恢复与取消级联的本地 Actor。"""

    def __init__(
        self,
        *,
        session_id: str,
        session_service: SessionService,
        message_service: MessageService,
        bus: AgentMessageBusPort,
        graph: AgentWorkflow,
        meta_tools: MetaToolRegistryPort,
        stream_hub: AgentStreamHubPort | None = None,
    ) -> None:
        if not session_id.strip():
            raise ValueError("RoutedAgent session_id cannot be empty.")
        self._session_id = session_id
        self._session_service = session_service
        self._message_service = message_service
        self._bus = bus
        self._graph = graph
        self._meta_tools = meta_tools
        self._stream_hub = stream_hub
        self._cached_name: str | None = None

        self._status = AgentStatus.IDLE
        self._status_lock = asyncio.Lock()
        self._cancel_requested = False
        self._drive_task: asyncio.Task[Any] | None = None

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def status(self) -> AgentStatus:
        return self._status

    async def set_status(self, status: AgentStatus) -> None:
        async with self._status_lock:
            self._status = status

    # ── 三个公开入口：消息 / 恢复 / 取消 ──────────────────────────────────────

    async def handle_message(
        self,
        message: AgentMessage,
        *,
        is_rpc: bool = False,
    ) -> AskOutcome | None:
        """统一消息入口：先校验状态再入库，按 IDLE / BUSY / SUSPENDED 分流。"""

        async with self._status_lock:
            if self._status == AgentStatus.SUSPENDED:
                if is_rpc:
                    raise ConflictError(
                        "Session is suspended awaiting user response; resume or cancel first.",
                        details={"session_id": self._session_id},
                    )
                await self._persist_inbound(message)
                return None

            session = await self._persist_inbound(message)
            if self._status in (AgentStatus.RUNNING, AgentStatus.QUEUED):
                self._status = AgentStatus.QUEUED
                logger.info(
                    "Agent '%s' is busy; message queued: session_id=%s",
                    self._display_name(session),
                    self._session_id,
                )
                return Queued(session_id=self._session_id) if is_rpc else None

            self._status = AgentStatus.RUNNING
            self._cancel_requested = False

        return await self._run_loop(session, is_rpc=is_rpc)

    async def handle_resume(
        self,
        *,
        suspend_id: str,
        responses: Mapping[str, Mapping[str, object]],
        is_rpc: bool = True,
    ) -> AskOutcome | None:
        """凭 ``suspend_id`` 与用户答复恢复执行：校验水位并原子 CAS 消费后续跑图。"""

        async with self._status_lock:
            if self._status in (AgentStatus.RUNNING, AgentStatus.QUEUED):
                raise SuspensionExpiredError(suspend_id, reason="session_busy")
            suspension, resolutions = await self._session_service.claim_suspension(
                session_id=self._session_id,
                suspend_id=suspend_id,
                responses=responses,
            )
            self._status = AgentStatus.RUNNING
            self._cancel_requested = False

        session = await self._session_service.get(self._session_id)
        return await self._run_loop(
            session,
            is_rpc=is_rpc,
            resume_context=ResumeContext(suspension=suspension, resolutions=resolutions),
        )

    async def handle_cancel(self) -> None:
        """取消本轮：中断在途工作流、作废挂起记录、级联子代理并归位 IDLE。"""

        self._cancel_requested = True
        if self._drive_task is not None and not self._drive_task.done():
            self._drive_task.cancel()
        await self._session_service.cancel_suspensions(self._session_id)

        children = await self._session_service.list_by_main_session(self._session_id)
        active_states = (AgentStatus.RUNNING, AgentStatus.QUEUED, AgentStatus.SUSPENDED)
        for child in children:
            if self._bus.get_status(child.id) in active_states:
                await self._bus.cancel(
                    CancelMessage(session_id=child.id, sender=MAIN_AGENT_NAME)
                )

        async with self._status_lock:
            self._status = AgentStatus.IDLE

    # ── 核心执行循环与挂起落盘 ────────────────────────────────────────────────

    async def _run_loop(
        self,
        session: Session,
        *,
        is_rpc: bool,
        resume_context: ResumeContext | None = None,
    ) -> AskOutcome | None:
        is_subagent = session.main_session_id is not None
        run_id: str | None = None
        final_message: Message | None = None
        result: dict[str, Any] = {}
        next_resume = resume_context

        try:
            while True:
                if self._cancel_requested:
                    raise asyncio.CancelledError

                started_at = time.perf_counter()
                run_id = uuid4().hex
                self._emit(RunStarted(), run_id=run_id)
                self._drive_task = asyncio.create_task(
                    self._drive(session, run_id=run_id, resume_context=next_resume)
                )
                next_resume = None
                result = await self._drive_task

                pending_items = tuple(result.get("pending_items") or ())
                if pending_items:
                    saved = await self._suspend(session, pending_items, result, run_id=run_id)
                    if not is_rpc:
                        return None
                    return Suspended(
                        session_id=self._session_id,
                        suspend_id=saved.id,
                        items=saved.pending_items,
                    )

                final_message = await self._finalize(session, result, started_at)
                self._emit(RunCompleted(message=final_message), run_id=run_id)
                async with self._status_lock:
                    if self._status == AgentStatus.QUEUED:
                        self._status = AgentStatus.RUNNING
                        continue
                    self._status = AgentStatus.IDLE
                    break
        except asyncio.CancelledError:
            logger.warning(
                "%s '%s' cancelled: session_id=%s",
                "Subagent" if is_subagent else "Agent",
                self._display_name(session),
                self._session_id,
            )
            self._emit(RunCancelled(), run_id=run_id)
            if is_subagent or not is_rpc:
                return None
            raise
        except Exception as exc:
            await self._handle_failure(session, exc, run_id=run_id, is_rpc=is_rpc)
            return None
        finally:
            self._drive_task = None

        assert final_message is not None
        if is_subagent:
            if not result.get("sent_to_main", False) and final_message.content.strip():
                await self._deliver_to_main(session, final_message.content)
            return None
        return Answered(message=final_message) if is_rpc else None

    async def _suspend(
        self,
        session: Session,
        pending_items: tuple[SuspendedItem, ...],
        result: Mapping[str, Any],
        *,
        run_id: str | None,
    ) -> Suspension:
        """持久化挂起快照、切态为 ``SUSPENDED`` 并向归属主会话广播事件。"""

        notify_session_id = session.main_session_id or self._session_id
        async with self._status_lock:
            saved = await self._session_service.create_suspension(
                session_id=self._session_id,
                notify_session_id=notify_session_id,
                pending_items=pending_items,
                turns=int(result.get("turns") or 0),
                scratch=dict(result.get("scratch") or {}),
                sent_to_main=bool(result.get("sent_to_main", False)),
            )
            self._status = AgentStatus.SUSPENDED

        for req in saved.requests:
            self._emit(req, run_id=run_id, session_id=notify_session_id)
        self._emit(
            RunSuspended(suspend_id=saved.id, interruptions=saved.requests),
            run_id=run_id,
            session_id=notify_session_id,
        )
        return saved

    # ── 内部辅助方法 ──────────────────────────────────────────────────────────

    async def _drive(
        self,
        session: Session,
        *,
        run_id: str,
        resume_context: ResumeContext | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": [],
            "tools": self._meta_tools.get_tools(session.allowed_tools),
            "caller_session_id": self._session_id,
            "main_session_id": session.main_session_id,
            "is_subagent": session.main_session_id is not None,
        }
        if resume_context is not None:
            kwargs["resume_context"] = resume_context

        hub = self._stream_hub
        if hub is None or not hub.has_subscribers(self._session_id):
            return await self._graph.ainvoke(**kwargs)
        return await self._graph.astream(
            **kwargs,
            on_event=lambda event: hub.emit(self._session_id, event, run_id=run_id),
        )

    async def _finalize(
        self,
        session: Session,
        result: Mapping[str, Any],
        started_at: float,
    ) -> Message:
        history = await self._session_service.history(self._session_id)
        assistants = [item for item in history if item.role == "assistant"]
        if not assistants:
            raise AgentInternalError(
                f"Agent '{self._display_name(session)}' completed without persisting "
                "an assistant message.",
                details={"session_id": self._session_id},
            )
        final_message = assistants[-1]
        logger.info(
            "Agent '%s' completed: session_id=%s seq=%s turns=%s elapsed_ms=%.1f",
            self._display_name(session),
            self._session_id,
            final_message.seq,
            result.get("turns", 0),
            (time.perf_counter() - started_at) * 1000,
        )
        return final_message

    async def _handle_failure(
        self,
        session: Session,
        failure: Exception,
        *,
        run_id: str | None,
        is_rpc: bool,
    ) -> None:
        is_remote = _involves_remote_service(failure)
        error_code = (
            "agent_execution_error"
            if is_remote
            else str(getattr(failure, "code", "internal_server_error"))
        )
        self._emit(RunError(code=error_code, message=str(failure)), run_id=run_id)
        await self.set_status(AgentStatus.ERROR)

        name = self._display_name(session)
        is_subagent = session.main_session_id is not None
        logger.exception(
            "%s '%s' invocation failed: session_id=%s",
            "Subagent" if is_subagent else "Agent",
            name,
            self._session_id,
        )
        if is_subagent:
            await self._deliver_to_main(
                session,
                f"subagent '{name}' failed: {type(failure).__name__}: {failure}",
            )
            return
        if is_rpc:
            error_cls = AgentExecutionError if is_remote else AgentInternalError
            raise error_cls(str(failure), details={"session_id": self._session_id}) from failure

    async def _persist_inbound(self, message: AgentMessage) -> Session:
        await self._message_service.add(
            session_id=self._session_id,
            message=ModelMessage.human(message.content, name=message.sender),
            metadata={
                "source": "agent" if message.sender and message.sender != "user" else "user",
                "name": message.sender,
                "kind": MessageKind.USER,
            },
        )
        return await self._session_service.get(self._session_id)

    async def _deliver_to_main(self, session: Session, content: str) -> None:
        owner_session_id = session.main_session_id
        if not owner_session_id:
            return
        name = self._display_name(session)
        try:
            await self._bus.dispatch(
                AgentMessage(
                    content=content,
                    sender=name,
                    session_id=owner_session_id,
                )
            )
        except Exception:
            logger.exception("Subagent '%s' failed to deliver to main_agent", name)

    def _emit(
        self,
        event: AgentStreamEvent,
        *,
        run_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        if self._stream_hub is not None:
            self._stream_hub.emit(session_id or self._session_id, event, run_id=run_id)

    def _display_name(self, session: Session) -> str:
        if self._cached_name is None:
            if session.main_session_id is None:
                self._cached_name = MAIN_AGENT_NAME
            else:
                marker = "_subagent_"
                self._cached_name = (
                    session.title.rsplit(marker, 1)[-1]
                    if marker in session.title
                    else "subagent"
                )
        return self._cached_name


__all__ = ["RoutedAgent"]
