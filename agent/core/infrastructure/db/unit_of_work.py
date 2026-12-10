"""Agent 的 SQLAlchemy 事务控制实现。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TypeVar

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agent.core.application.ports.repositories import (
    MessageRepository,
    SessionRepository,
    SuspensionRepository,
    UnitOfWork,
    UnitOfWorkRunner,
)
from agent.core.infrastructure.db.repositories import (
    SqlAlchemyMessageRepository,
    SqlAlchemySessionRepository,
    SqlAlchemySuspensionRepository,
)

T = TypeVar("T")


class SqlAlchemyUnitOfWork(UnitOfWork):
    """绑定单次短事务 AsyncSession 与对应仓储的视图对象。"""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._sessions: SessionRepository = SqlAlchemySessionRepository(session)
        self._messages: MessageRepository = SqlAlchemyMessageRepository(session)
        self._suspensions: SuspensionRepository = SqlAlchemySuspensionRepository(session)

    @property
    def sessions(self) -> SessionRepository:
        return self._sessions

    @property
    def messages(self) -> MessageRepository:
        return self._messages

    @property
    def suspensions(self) -> SuspensionRepository:
        return self._suspensions


class SqlAlchemyUnitOfWorkRunner(UnitOfWorkRunner):
    """每次 run() 现场创建独立 AsyncSession，成功提交、异常回滚并自动关闭。"""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def run(self, fn: Callable[[UnitOfWork], Awaitable[T]]) -> T:
        async with self._session_factory() as session:
            uow = SqlAlchemyUnitOfWork(session)
            try:
                result = await fn(uow)
                await session.commit()
                return result
            except BaseException:
                await session.rollback()
                raise


__all__ = ["SqlAlchemyUnitOfWork", "SqlAlchemyUnitOfWorkRunner"]
