"""进程内异步消息总线抽象端口。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, Protocol, runtime_checkable

from agent.core.domain.multi_agent import (
    AgentMessage,
    AgentStatus,
    CancelMessage,
    ResumeMessage,
)

DispatchHandler = Callable[[AgentMessage], Awaitable[Coroutine[Any, Any, Any]]]
CancelHandler = Callable[[CancelMessage], Coroutine[Any, Any, Any]]
ResumeHandler = Callable[[ResumeMessage], Coroutine[Any, Any, Any]]
StatusHandler = Callable[[str], AgentStatus]


@runtime_checkable
class AgentMessageBusPort(Protocol):
    """进程内异步消息投递与控制面取消/恢复总线端口。

    将投递方（``SendMessageTool``、``RoutedAgent``、``InterruptionService``）与调度执行器
    （``AgentRuntimeManager``）彻底解耦：投递方只向总线发布消息，
    总线统一创建并托管后台 ``asyncio.Task`` 直到 ``stop()`` 排空。
    """

    def register_handlers(
        self,
        *,
        on_dispatch: DispatchHandler,
        on_cancel: CancelHandler,
        on_resume: ResumeHandler | None = None,
        on_status: StatusHandler | None = None,
    ) -> None:
        """注册消息投递、取消、恢复与只读状态查询处理器。"""

        ...

    def get_status(self, session_id: str) -> AgentStatus:
        """同步只读查询指定会话当前运行态（未实例化时返回 ``AgentStatus.IDLE``）。"""

        ...

    async def dispatch(self, message: AgentMessage) -> None:
        """解析目标并将异步处理任务交由总线后台托管，立即返回。"""

        ...

    async def cancel(self, message: CancelMessage) -> None:
        """将取消指令交由总线后台托管，立即返回。"""

        ...

    async def resume(self, message: ResumeMessage) -> None:
        """将恢复指令交由总线后台托管（供子代理挂起批次全部答复后异步唤醒），立即返回。"""

        ...

    async def stop(self) -> None:
        """等待总线托管的全部在途后台任务（含级联衍生任务）完成。"""

        ...


__all__ = [
    "AgentMessageBusPort",
    "CancelHandler",
    "DispatchHandler",
    "ResumeHandler",
    "StatusHandler",
]
