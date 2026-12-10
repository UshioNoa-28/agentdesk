"""Agent 流式输出的强类型领域事件与会话信封。

流式事件是运行期的临时产物：由工作流、运行时与中断 broker 在执行期间产生，
经进程内 ``StreamHub`` 同步广播给对应 ``session_id`` 的订阅回调，不落库、
不参与持久化。UI 层的 dict 序列化由 ``tui.payloads`` 在边界一次性完成。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from agent.core.domain.interruption import (
    AskUserRequest,
    InterruptionRequest,
    PermissionRequest,
)
from agent.core.domain.messages import Message
from agent.core.domain.model_messages import ToolCall


@dataclass(frozen=True, slots=True)
class TextDelta:
    """模型增量输出的一段可见文本。"""

    content: str


@dataclass(frozen=True, slots=True)
class ToolResultEvent:
    """一次工具调用执行完成；``call`` 保留发起时的 ID、名称和参数。"""

    call: ToolCall
    content: str


@dataclass(frozen=True, slots=True)
class RunStarted:
    """一轮 Agent 执行开始。"""


@dataclass(frozen=True, slots=True)
class RunCompleted:
    """一轮 Agent 执行完成，携带持久化后的最终 assistant 消息。"""

    message: Message


@dataclass(frozen=True, slots=True)
class RunSuspended:
    """一轮 Agent 执行因人机中断挂起并落库，等待外部凭 ``suspend_id`` 恢复。"""

    suspend_id: str
    interruptions: tuple[InterruptionRequest, ...]


@dataclass(frozen=True, slots=True)
class RunCancelled:
    """一轮 Agent 执行被显式取消。"""


@dataclass(frozen=True, slots=True)
class RunError:
    """一轮 Agent 执行异常失败。"""

    code: str
    message: str


AgentStreamEvent = Union[
    TextDelta,
    ToolCall,
    ToolResultEvent,
    PermissionRequest,
    AskUserRequest,
    RunStarted,
    RunCompleted,
    RunSuspended,
    RunCancelled,
    RunError,
]


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """投递给会话订阅者的强类型事件，标明所属会话与执行轮次。"""

    session_id: str
    payload: AgentStreamEvent
    run_id: str | None = None


__all__ = [
    "AgentStreamEvent",
    "RunCancelled",
    "RunCompleted",
    "RunError",
    "RunStarted",
    "RunSuspended",
    "StreamEvent",
    "TextDelta",
    "ToolResultEvent",
]
