"""Agent Message 持久化应用服务。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.ports.repositories import UnitOfWork, UnitOfWorkRunner
from agent.core.application.services.session_service import SessionService
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage
from agent.exceptions import SessionNotFoundError


def _metadata_with_default_kind(
    message: ModelMessage,
    metadata: Mapping[str, object] | None,
) -> dict[str, object]:
    """未显式给 kind 时按消息角色推导默认领域分类。"""

    meta = dict(metadata or {})
    if "kind" not in meta:
        if message.role == "human":
            meta["kind"] = MessageKind.USER
        elif message.role == "assistant":
            meta["kind"] = (
                MessageKind.ASSISTANT_TOOL_CALL
                if message.tool_calls
                else MessageKind.ASSISTANT_ANSWER
            )
        elif message.role == "system":
            meta["kind"] = MessageKind.SYSTEM
        elif message.role == "tool":
            meta["kind"] = MessageKind.TOOL_RESULT
    if message.reasoning_content and "reasoning_content" not in meta:
        meta["reasoning_content"] = message.reasoning_content
    return meta


class MessageService:
    """组合短事务执行器与 SessionService（history 委托）。"""

    def __init__(
        self,
        *,
        uow_runner: UnitOfWorkRunner,
        session_service: SessionService,
    ) -> None:
        self._uow = uow_runner
        self._session_service = session_service

    async def add(
        self,
        *,
        session_id: str,
        message: ModelMessage,
        metadata: Mapping[str, object] | None = None,
    ) -> Message:
        """在一个短事务中追加消息，seq 由仓储原子分配。"""

        payload_meta = _metadata_with_default_kind(message, metadata)

        async def _tx(uow: UnitOfWork) -> Message:
            stored = await uow.messages.add_with_next_seq(
                session_id=session_id,
                message=message,
                metadata=payload_meta,
            )
            if stored is None:
                raise SessionNotFoundError(session_id)
            return stored

        return await self._uow.run(_tx)

    async def history(self, session_id: str) -> list[Message]:
        """委托 SessionService 读取完整的可继承历史。"""

        return await self._session_service.history(session_id)


__all__ = ["MessageService"]
