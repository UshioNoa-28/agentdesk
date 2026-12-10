"""Agent 流式事件的进程内订阅端口。

按 ``session_id`` 解耦“触发执行”与“监听输出”：消费者注册同步回调并在需要时
注销；工作流与运行时通过同步的 ``emit`` 直接调用活跃监听器，
无人监听时静默返回 ``False``。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, TypeAlias

from agent.core.domain.streaming import AgentStreamEvent, StreamEvent

StreamCallback: TypeAlias = Callable[[AgentStreamEvent], None]
StreamListener: TypeAlias = Callable[[StreamEvent], None]
DisconnectListener: TypeAlias = Callable[[str], None]
Unsubscribe: TypeAlias = Callable[[], None]


class AgentStreamHubPort(Protocol):
    """按 ``session_id`` 维护同步订阅回调的进程内事件分发器。"""

    def subscribe(self, session_id: str, listener: StreamListener) -> Unsubscribe:
        """注册会话监听器，返回幂等的注销函数。"""

        ...

    def on_disconnect(self, listener: DisconnectListener) -> Unsubscribe:
        """注册会话失去全部监听器时的回调，返回幂等的注销函数。"""

        ...

    def has_subscribers(self, session_id: str) -> bool:
        """返回该会话当前是否存在至少一个活跃监听器。"""

        ...

    def emit(
        self,
        session_id: str,
        event: AgentStreamEvent,
        *,
        run_id: str | None = None,
    ) -> bool:
        """向会话当前监听器同步广播事件；至少投递成功一个监听器时返回 ``True``。"""

        ...

    def close(self) -> None:
        """关闭 Hub，注销全部监听器并通知失联回调。"""

        ...


__all__ = [
    "AgentStreamHubPort",
    "DisconnectListener",
    "StreamCallback",
    "StreamListener",
    "Unsubscribe",
]
