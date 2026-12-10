"""Multi-Agent 领域模型与通信载荷。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from agent.core.domain.exceptions import DomainValidationError, MessageRoutingError
from agent.core.domain.interruption import InterruptionRequest, SuspendedItem
from agent.core.domain.messages import Message
from agent.core.domain.time import utc_now


class AgentStatus(StrEnum):
    """RoutedAgent 智能体生命周期状态机。"""

    IDLE = "idle"
    RUNNING = "running"
    QUEUED = "queued"
    SUSPENDED = "suspended"
    ERROR = "error"


MAIN_AGENT_NAME = "main_agent"

# 保留名：子代理一律不许占用。
# - main_agent：可伪造主控 sender 身份，绕过星形拓扑约束向其它子代理发消息；
# - user：会污染消息来源判定（source == "user"），带偏压缩锚点解析。
RESERVED_AGENT_NAMES = frozenset({MAIN_AGENT_NAME, "user"})


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """智能体总线统一消息载荷（覆盖主控 RPC、主控事件与子代理任务）。

    目标角色最终由会话本身的 ``main_session_id`` 决定；``recipient`` 默认为
    ``MAIN_AGENT_NAME``，用于星形拓扑校验与子代理裸名路由：

    - 自环禁止：``sender == recipient`` 构造即拒；
    - 星形拓扑：非主控发起的消息只能投递给 ``MAIN_AGENT_NAME``。
    """

    content: str
    sender: str
    session_id: str
    recipient: str = MAIN_AGENT_NAME
    id: str = field(default_factory=lambda: str(uuid4()))
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        content = self.content.strip()
        sender = self.sender.strip()
        recipient = self.recipient.strip()
        session_id = self.session_id.strip()
        if not content:
            raise DomainValidationError("Message content is required and cannot be empty.")
        if not sender:
            raise DomainValidationError("Sender is required and cannot be empty.")
        if not recipient:
            raise DomainValidationError("Recipient is required and cannot be empty.")
        if not session_id:
            raise DomainValidationError("Session id is required and cannot be empty.")
        object.__setattr__(self, "content", content)
        object.__setattr__(self, "sender", sender)
        object.__setattr__(self, "recipient", recipient)
        object.__setattr__(self, "session_id", session_id)

        if sender == recipient:
            detail = (
                "The main agent should simply continue its turn."
                if recipient == MAIN_AGENT_NAME
                else ""
            )
            raise MessageRoutingError(
                "self_message_not_allowed",
                f"Cannot send a message to yourself ('{recipient}')."
                + (f" {detail}" if detail else ""),
            )
        if recipient != MAIN_AGENT_NAME and sender != MAIN_AGENT_NAME:
            raise MessageRoutingError(
                "star_topology_violation",
                f"Subagents may only send messages to '{MAIN_AGENT_NAME}' "
                "(star topology); a subagent cannot dispatch tasks to peers.",
            )


@dataclass(frozen=True, slots=True)
class CancelMessage:
    """取消目标 actor 当前轮次的控制面事件（fire-and-forget，不入库、不驱动工作流）。

    刻意**不并入** :data:`BusMessage`：BusMessage 是"要落库、可能驱动一轮"的数据面
    载荷，而 cancel 是纯控制面信号，只中断在途的 drive task 并级联给自己的 RUNNING
    子代理。``session_id`` 即路由锚点（目标 actor 的会话 ID，也是 publish 的 key）。
    """

    session_id: str
    sender: str
    id: str = field(default_factory=lambda: str(uuid4()))
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        sender = self.sender.strip()
        session_id = self.session_id.strip()
        if not sender:
            raise DomainValidationError("Sender is required and cannot be empty.")
        if not session_id:
            raise DomainValidationError("Session id is required and cannot be empty.")
        object.__setattr__(self, "sender", sender)
        object.__setattr__(self, "session_id", session_id)



@dataclass(frozen=True, slots=True)
class ResumeMessage:
    """控制面恢复信号：用于子代理挂起批次经总线异步恢复执行。"""

    suspend_id: str
    session_id: str
    responses: Mapping[str, Mapping[str, object]]
    sender: str = "system"
    id: str = field(default_factory=lambda: str(uuid4()))
    created_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        suspend_id = self.suspend_id.strip()
        sender = self.sender.strip()
        session_id = self.session_id.strip()
        if not suspend_id:
            raise DomainValidationError("suspend_id is required and cannot be empty.")
        if not sender:
            raise DomainValidationError("Sender is required and cannot be empty.")
        if not session_id:
            raise DomainValidationError("Session id is required and cannot be empty.")
        object.__setattr__(self, "suspend_id", suspend_id)
        object.__setattr__(self, "sender", sender)
        object.__setattr__(self, "session_id", session_id)
        object.__setattr__(
            self,
            "responses",
            {str(k): dict(v) for k, v in self.responses.items()},
        )


@dataclass(frozen=True, slots=True)
class Answered:
    """本轮工作流跑完，产出最终 AssistantMessage。"""

    message: Message


@dataclass(frozen=True, slots=True)
class Queued:
    """消息已入库，本轮不产出回复。

    会话已有 turn 在跑，因此不驱动新的工作流；运行中的 turn 会重读完整历史，
    这条消息是否被它当作待办指令并不保证。调用方不应重发同一问题。
    """

    session_id: str


@dataclass(frozen=True, slots=True)
class Suspended:
    """本轮因权限审批或用户澄清在工具执行前挂起，已落盘并释放协程栈。"""

    session_id: str
    suspend_id: str
    items: tuple[SuspendedItem, ...]

    @property
    def interruptions(self) -> tuple[InterruptionRequest, ...]:
        return tuple(item.request for item in self.items)


AskOutcome = Answered | Queued | Suspended


__all__ = [
    "MAIN_AGENT_NAME",
    "RESERVED_AGENT_NAMES",
    "AgentMessage",
    "AskOutcome",
    "Answered",
    "CancelMessage",
    "Queued",
    "ResumeMessage",
    "Suspended",
    "AgentStatus",
]
