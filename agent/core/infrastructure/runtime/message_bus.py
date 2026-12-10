"""进程内异步消息总线实现：统一后台 task 调度与生命周期排空。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

from agent.core.application.ports.runtime.bus import (
    AgentMessageBusPort,
    CancelHandler,
    DispatchHandler,
    ResumeHandler,
    StatusHandler,
)
from agent.core.domain.multi_agent import (
    MAIN_AGENT_NAME,
    AgentMessage,
    AgentStatus,
    CancelMessage,
    ResumeMessage,
)

logger = logging.getLogger(__name__)


class AsyncMessageBus(AgentMessageBusPort):
    """基于 ``asyncio.create_task`` 的进程级消息总线。"""

    def __init__(self) -> None:
        self._on_dispatch: DispatchHandler | None = None
        self._on_cancel: CancelHandler | None = None
        self._on_resume: ResumeHandler | None = None
        self._on_status: StatusHandler | None = None
        self._in_flight: set[asyncio.Task[Any]] = set()

    def register_handlers(
        self,
        *,
        on_dispatch: DispatchHandler,
        on_cancel: CancelHandler,
        on_resume: ResumeHandler | None = None,
        on_status: StatusHandler | None = None,
    ) -> None:
        self._on_dispatch = on_dispatch
        self._on_cancel = on_cancel
        self._on_resume = on_resume
        self._on_status = on_status

    def get_status(self, session_id: str) -> AgentStatus:
        if self._on_status is None:
            return AgentStatus.IDLE
        return self._on_status(session_id)

    def _spawn(self, coro: Coroutine[Any, Any, Any], *, label: str) -> None:
        """统一创建并托管后台 Task：记异常日志并在 stop() 时排空。"""

        async def _runner() -> None:
            try:
                await coro
            except asyncio.CancelledError:
                logger.debug("[MessageBus] Background task cancelled: %s", label)
            except Exception:
                logger.exception("[MessageBus] Unhandled exception in %s", label)

        task = asyncio.create_task(_runner())
        self._in_flight.add(task)
        task.add_done_callback(self._in_flight.discard)

    async def dispatch(self, message: AgentMessage) -> None:
        if self._on_dispatch is None:
            raise RuntimeError("MessageBus dispatch handler is not registered.")
        coro = await self._on_dispatch(message)
        target = (
            f"main:{message.session_id}"
            if message.recipient == MAIN_AGENT_NAME
            else f"sub:{message.recipient}@{message.session_id}"
        )
        self._spawn(coro, label=f"dispatch({target})")

    async def cancel(self, message: CancelMessage) -> None:
        if self._on_cancel is None:
            raise RuntimeError("MessageBus cancel handler is not registered.")
        coro = self._on_cancel(message)
        self._spawn(coro, label=f"cancel({message.session_id})")

    async def resume(self, message: ResumeMessage) -> None:
        if self._on_resume is None:
            raise RuntimeError("MessageBus resume handler is not registered.")
        coro = self._on_resume(message)
        self._spawn(coro, label=f"resume({message.session_id})")

    async def stop(self) -> None:
        """排空总线托管的全部在途后台任务（含级联生成的新任务）。"""

        while self._in_flight:
            pending = tuple(self._in_flight)
            await asyncio.gather(*pending, return_exceptions=True)


__all__ = ["AsyncMessageBus"]
