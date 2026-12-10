"""Agent 问答与挂起恢复用例服务实现。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.ports.runtime import AgentRuntimePort
from agent.core.domain.interruption import Suspension
from agent.core.domain.multi_agent import AgentMessage, AskOutcome, CancelMessage


class AgentService:
    """把外部用户输入、恢复答复与取消信号投递给多智能体运行时。"""

    def __init__(
        self,
        *,
        runtime: AgentRuntimePort,
    ) -> None:
        self._runtime = runtime

    async def ask(
        self,
        *,
        session_id: str,
        question: str,
        sender: str,
    ) -> AskOutcome:
        """投递用户问题并返回本轮结果（``Answered`` / ``Queued`` / ``Suspended``）。"""

        return await self._runtime.send_message(
            AgentMessage(
                content=question,
                sender=sender,
                session_id=session_id,
            )
        )

    async def resume(
        self,
        *,
        suspend_id: str,
        responses: Mapping[str, Mapping[str, object]],
        sender: str = "user",
    ) -> AskOutcome:
        """凭 ``suspend_id`` 与用户答复恢复挂起执行。"""

        return await self._runtime.resume(
            suspend_id=suspend_id,
            responses=responses,
            sender=sender,
        )

    async def list_suspensions(self, *, session_id: str) -> list[Suspension]:
        """查询归属指定主会话（含其子代理）的活跃挂起记录。"""

        return await self._runtime.list_suspensions(session_id)

    async def cancel(
        self,
        *,
        session_id: str,
        sender: str,
    ) -> None:
        """中断该会话主控在途的一轮（fire-and-forget），并向下级联取消子代理与挂起记录。"""

        await self._runtime.cancel(
            CancelMessage(
                session_id=session_id,
                sender=sender,
            )
        )


__all__ = ["AgentService"]
