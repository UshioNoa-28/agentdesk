"""事务边界 UnitOfWork 与短事务执行器端口协议。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol, TypeVar

from agent.core.application.ports.repositories.repositories import (
    MessageRepository,
    SessionRepository,
    SuspensionRepository,
)

T = TypeVar("T")


class UnitOfWork(Protocol):
    """单次短事务内的仓储聚合视图。"""

    @property
    def sessions(self) -> SessionRepository: ...

    @property
    def messages(self) -> MessageRepository: ...

    @property
    def suspensions(self) -> SuspensionRepository: ...


class UnitOfWorkRunner(Protocol):
    """为每次数据库操作开启独立短事务并自动提交或回滚的执行器端口。"""

    async def run(self, fn: Callable[[UnitOfWork], Awaitable[T]]) -> T: ...


__all__ = ["UnitOfWork", "UnitOfWorkRunner"]
