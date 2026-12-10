"""Multi-Agent 运行时总线抽象端口。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from agent.core.domain.interruption import Suspension
from agent.core.domain.multi_agent import AgentMessage, AskOutcome, CancelMessage


@runtime_checkable
class AgentRuntimePort(Protocol):
    """把外部 RPC 请求与取消指令路由到目标智能体的运行时端口。

    两种传输语义：

    - ``send_message``（RPC）：仅主会话的外部同步入口，等待本轮结果；
    - ``cancel``（控制面）：fire-and-forget 中断目标当前轮次，不等待结果。

    注：流式输出通过 ``AgentStreamHubPort.subscribe(session_id, ...)`` 独立订阅，
    agent 间的异步投递由 ``AgentMessageBusPort.dispatch`` 负责。
    """

    async def send_message(self, message: AgentMessage) -> AskOutcome:
        """RPC 驱动主会话并返回本轮结果。

        会话已有 turn 在跑时消息照常入库，返回 ``Queued``；命中中断边界返回 ``Suspended``。
        """

        ...

    async def resume(
        self,
        *,
        suspend_id: str,
        responses: Mapping[str, Mapping[str, object]],
        sender: str = "user",
    ) -> AskOutcome:
        """凭 ``suspend_id`` 与用户答复恢复挂起执行（主控同步跑完，子代理后台异步恢复）。"""

        ...

    async def list_suspensions(self, session_id: str) -> list[Suspension]:
        """查询归属指定主会话（含其子代理）的全部活跃挂起记录。"""

        ...

    async def cancel(self, message: CancelMessage) -> None:
        """发布控制面取消事件，立即返回（fire-and-forget）。

        目标 actor 在途的那一轮会被中断（其 drive task 收到 CancelledError），
        并由其自身向 RUNNING 子代理级联取消。等待 ask RPC 的调用方会因此收到
        CancelledError —— 这是取消的预期出口。
        """

        ...

    @property
    def is_running(self) -> bool:
        """后台消息循环是否已启动。"""

        ...

    async def stop(self) -> None:
        """等待在途消息处理完毕后停止后台消息循环。"""

        ...


__all__ = ["AgentRuntimePort"]
