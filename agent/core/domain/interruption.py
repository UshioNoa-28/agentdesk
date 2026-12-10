"""Suspend / Resume 的精简领域模型（对应 SQLite 单表 ``suspensions``）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TypeAlias, Union

from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.permissions import PermissionDecision
from agent.core.domain.time import utc_now


class SuspensionStatus(StrEnum):
    """挂起记录状态。"""

    SUSPENDED = "suspended"
    RESUMED = "resumed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class PermissionRequest:
    """工具提权/越界审批请求。"""

    interruption_id: str
    session_id: str
    tool_call_id: str
    name: str
    arguments: dict[str, object]
    allow_always: bool = False

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "arguments": dict(self.arguments),
            "allow_always": self.allow_always,
        }


@dataclass(frozen=True, slots=True)
class AskUserRequest:
    """模型向用户发起带选项澄清提问的请求。"""

    interruption_id: str
    session_id: str
    question: str
    options: tuple[str, ...]
    recommended: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "question": self.question,
            "options": list(self.options),
            "recommended": self.recommended,
        }


InterruptionRequest: TypeAlias = Union[PermissionRequest, AskUserRequest]


@dataclass(frozen=True, slots=True)
class SuspendedItem:
    """单个需要用户确认的挂起工具项（自带原 ``ToolCall`` 与交互请求）。"""

    call: ToolCall
    request: InterruptionRequest

    @property
    def id(self) -> str:
        return self.request.interruption_id

    @property
    def tool_call_id(self) -> str:
        return self.call.id

    @property
    def kind(self) -> str:
        return "permission" if isinstance(self.request, PermissionRequest) else "ask_user"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "call": {
                "id": self.call.id,
                "name": self.call.name,
                "arguments": dict(self.call.arguments),
            },
            "request": self.request.to_payload(),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, object],
        *,
        notify_session_id: str,
    ) -> "SuspendedItem":
        item_id = str(data.get("id") or "")
        kind = str(data.get("kind") or "")
        raw_call = data.get("call")
        call_map = raw_call if isinstance(raw_call, Mapping) else {}
        raw_call_args = call_map.get("arguments")
        call = ToolCall(
            id=str(call_map.get("id") or data.get("tool_call_id") or ""),
            name=str(call_map.get("name") or ""),
            arguments=dict(raw_call_args) if isinstance(raw_call_args, Mapping) else {},
        )
        raw_req = data.get("request")
        payload = raw_req if isinstance(raw_req, Mapping) else {}
        if kind == "permission":
            raw_args = payload.get("arguments")
            request: InterruptionRequest = PermissionRequest(
                interruption_id=item_id,
                session_id=notify_session_id,
                tool_call_id=call.id,
                name=str(payload.get("name") or call.name),
                arguments=dict(raw_args) if isinstance(raw_args, Mapping) else dict(call.arguments),
                allow_always=bool(payload.get("allow_always", False)),
            )
        else:
            raw_options = payload.get("options")
            options = (
                tuple(str(entry) for entry in raw_options)
                if isinstance(raw_options, (list, tuple))
                else ()
            )
            request = AskUserRequest(
                interruption_id=item_id,
                session_id=notify_session_id,
                question=str(payload.get("question") or ""),
                options=options,
                recommended=(
                    str(payload["recommended"])
                    if payload.get("recommended") is not None
                    else None
                ),
            )
        return cls(call=call, request=request)


@dataclass(frozen=True, slots=True)
class Suspension:
    """SQLite 单表 ``suspensions`` 持久化的一次挂起记录。"""

    id: str
    session_id: str
    notify_session_id: str
    status: SuspensionStatus
    anchor_seq: int
    turns: int
    scratch: dict[str, object]
    sent_to_main: bool
    pending_items: tuple[SuspendedItem, ...]
    created_at: datetime = field(default_factory=utc_now)

    @property
    def requests(self) -> tuple[InterruptionRequest, ...]:
        return tuple(item.request for item in self.pending_items)

    def to_state_dict(self) -> dict[str, object]:
        return {
            "turns": self.turns,
            "scratch": dict(self.scratch),
            "sent_to_main": self.sent_to_main,
            "pending_items": [item.to_dict() for item in self.pending_items],
        }

    def build_resolutions(
        self,
        responses: Mapping[str, Mapping[str, object]],
    ) -> dict[str, dict[str, object]]:
        """校验并按 ``tool_call_id`` 归一化用户答复（兼容按 ``item.id`` 索引）。"""

        if not isinstance(responses, Mapping):
            raise DomainValidationError("responses must be a mapping.")

        valid_decisions = tuple(PermissionDecision)
        resolutions: dict[str, dict[str, object]] = {}
        for item in self.pending_items:
            raw = responses.get(item.tool_call_id)
            if raw is None:
                raw = responses.get(item.id)
            if raw is None or not isinstance(raw, Mapping):
                raise DomainValidationError(
                    f"Missing response for suspended item '{item.tool_call_id}' (id='{item.id}')."
                )
            if isinstance(item.request, PermissionRequest):
                decision = str(raw.get("decision") or "").strip().lower()
                if decision == "once":
                    decision = PermissionDecision.ALLOW.value
                elif decision == "always":
                    decision = PermissionDecision.ALLOW_ALWAYS.value
                if decision not in valid_decisions:
                    raise DomainValidationError(
                        "Permission decision must be 'allow', 'allow_always', or 'reject'."
                    )
                resolutions[item.tool_call_id] = {"decision": decision}
            else:
                if "answer" not in raw:
                    raise DomainValidationError(
                        f"Missing 'answer' for ask_user item '{item.tool_call_id}'."
                    )
                resolutions[item.tool_call_id] = {"answer": str(raw.get("answer") or "")}
        return resolutions


@dataclass(frozen=True, slots=True)
class ResumeContext:
    """传给 ``AgentGraph`` 以从 ``execute_tools`` 恢复执行的上下文。"""

    suspension: Suspension
    resolutions: Mapping[str, Mapping[str, object]]


__all__ = [
    "AskUserRequest",
    "InterruptionRequest",
    "PermissionRequest",
    "ResumeContext",
    "SuspendedItem",
    "Suspension",
    "SuspensionStatus",
]
