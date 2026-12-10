"""异常映射：领域/应用异常到入口层统一的 ``AgentApiError``。

状态码沿用原 HTTP 语义表（404 资源不存在、409 锁与冲突、502 Agent 执行
失败、400 领域校验），现为进程内错误契约；表外的异常一律 500。
本模块只处理"同步调用抛出的异常"这一条边界；流式失败走
``payloads.error_frame``，两者不合并，避免同一错误被表达两次。

``CancelledError`` 不属于这里：它不是 ``Exception``，取消不会被翻译成 500。
"""

from __future__ import annotations

from agent.exceptions import (
    AgentExecutionError,
    ConflictError,
    DomainError,
    LockBusyError,
    ResourceNotFoundError,
    SessionDeletionConflictError,
    SessionNotFoundError,
    SuspensionExpiredError,
    SuspensionNotFoundError,
)
from tui.ports import AgentApiError

STATUS_BY_EXCEPTION: tuple[tuple[tuple[type[Exception], ...], int], ...] = (
    (
        (
            SessionNotFoundError,
            SuspensionNotFoundError,
            ResourceNotFoundError,
        ),
        404,
    ),
    (
        (
            SuspensionExpiredError,
            SessionDeletionConflictError,
            LockBusyError,
            ConflictError,
        ),
        409,
    ),
    ((AgentExecutionError,), 502),
    ((DomainError,), 400),
)


def translate(exc: Exception) -> AgentApiError:
    """把领域/应用异常映射成入口层统一的 AgentApiError。"""

    for types, status_code in STATUS_BY_EXCEPTION:
        if isinstance(exc, types):
            message = getattr(exc, "message", None) or str(exc)
            return AgentApiError(str(message), status_code=status_code)
    return AgentApiError(str(exc), status_code=500)


__all__ = ["STATUS_BY_EXCEPTION", "translate"]
