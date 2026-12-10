"""载荷形状：领域对象到 JSON-safe dict 的转换。

本模块是 UI 与嵌入式运行时之间的数据契约：时间戳是 isoformat 字符串，
枚举以其字符串值出现，``tool_calls`` 展开为 ``{id, name, arguments}`` 列表，
``metadata`` 保持开放；流式强类型事件在此处一次性序列化给 UI 消费。
"""

from __future__ import annotations

from typing import Any, TypedDict

from agent.core.domain.entities import Session
from agent.core.domain.interruption import (
    AskUserRequest,
    PermissionRequest,
    SuspendedItem,
    Suspension,
)
from agent.core.domain.messages import Message
from agent.core.domain.streaming import (
    AgentStreamEvent,
    RunCancelled,
    RunCompleted,
    RunError,
    RunStarted,
    RunSuspended,
    StreamEvent,
    TextDelta,
    ToolResultEvent,
)


class ToolCallPayload(TypedDict):
    """Assistant 一次返回的单个工具调用。"""

    id: str
    name: str
    arguments: dict[str, Any]


class MessagePayload(TypedDict):
    """持久化 Message 的 wire 形状。"""

    id: str
    session_id: str
    seq: int
    role: str
    content: str
    tool_call_id: str | None
    tool_name: str | None
    tool_calls: list[ToolCallPayload]
    metadata: dict[str, Any]
    created_at: str


class SessionPayload(TypedDict):
    """Session 的 wire 形状。"""

    id: str
    title: str
    user_id: str
    parent_session_id: str | None
    main_session_id: str | None
    allowed_tools: list[str]
    parent_last_seq: int | None
    created_at: str
    updated_at: str


def message_payload(message: Message) -> MessagePayload:
    """Message 的 wire 形状：JSON-safe 键值，时间戳 isoformat。"""

    return {
        "id": message.id,
        "session_id": message.session_id,
        "seq": message.seq,
        "role": message.role,
        "content": message.content,
        "tool_call_id": message.tool_call_id,
        "tool_name": message.tool_name,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": dict(call.arguments)}
            for call in message.tool_calls
        ],
        "metadata": dict(message.metadata),
        "created_at": message.created_at.isoformat(),
    }


def session_payload(session: Session) -> SessionPayload:
    """Session 的 wire 形状。"""

    return {
        "id": session.id,
        "title": session.title,
        "user_id": session.user_id,
        "parent_session_id": session.parent_session_id,
        "main_session_id": session.main_session_id,
        "allowed_tools": list(session.allowed_tools),
        "parent_last_seq": session.parent_last_seq,
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }


def suspended_item_payload(item: SuspendedItem) -> dict[str, Any]:
    """把单条待确认挂起项转成 UI 消费的 JSON-safe 字典。"""

    if isinstance(item.request, PermissionRequest):
        return {
            "id": item.id,
            "tool_call_id": item.tool_call_id,
            "kind": item.kind,
            "permission_id": item.id,
            "session_id": item.request.session_id,
            "name": item.request.name,
            "arguments": dict(item.request.arguments),
            "allow_always": item.request.allow_always,
        }
    return {
        "id": item.id,
        "tool_call_id": item.tool_call_id,
        "kind": item.kind,
        "interruption_id": item.id,
        "session_id": item.request.session_id,
        "question": item.request.question,
        "options": list(item.request.options),
        "recommended": item.request.recommended,
    }


def suspension_payload(suspension: Suspension) -> dict[str, Any]:
    """把持久化 ``Suspension`` 转成 UI 消费的 JSON-safe 字典。"""

    return {
        "suspend_id": suspension.id,
        "session_id": suspension.session_id,
        "notify_session_id": suspension.notify_session_id,
        "anchor_seq": suspension.anchor_seq,
        "items": [suspended_item_payload(item) for item in suspension.pending_items],
        "created_at": suspension.created_at.isoformat(),
    }


def _stream_event_body(event: AgentStreamEvent) -> tuple[str, dict[str, Any]]:
    """把领域流式事件映射为 (事件名, JSON-safe 载荷)。"""

    if isinstance(event, TextDelta):
        return "text_delta", {"content": event.content}
    if isinstance(event, ToolResultEvent):
        return "tool_result", {
            "tool_call_id": event.call.id,
            "name": event.call.name,
            "arguments": dict(event.call.arguments),
            "content": event.content,
        }
    if isinstance(event, PermissionRequest):
        return "permission_request", {
            "permission_id": event.interruption_id,
            "session_id": event.session_id,
            "tool_call_id": event.tool_call_id,
            "name": event.name,
            "arguments": dict(event.arguments),
            "allow_always": event.allow_always,
        }
    if isinstance(event, AskUserRequest):
        return "ask_user_request", {
            "interruption_id": event.interruption_id,
            "session_id": event.session_id,
            "question": event.question,
            "options": list(event.options),
            "recommended": event.recommended,
        }
    if isinstance(event, RunStarted):
        return "run_started", {}
    if isinstance(event, RunCompleted):
        return "message_end", {"message": message_payload(event.message)}
    if isinstance(event, RunSuspended):
        return "run_suspended", {
            "suspend_id": event.suspend_id,
            "items": [
                {
                    "kind": "permission" if isinstance(req, PermissionRequest) else "ask_user",
                    "id": req.interruption_id,
                    **(_stream_event_body(req)[1]),
                }
                for req in event.interruptions
            ],
        }
    if isinstance(event, RunCancelled):
        return "cancelled", {}
    if isinstance(event, RunError):
        return "error", {"code": event.code, "message": event.message}
    return "tool_call", {
        "id": event.id,
        "name": event.name,
        "arguments": dict(event.arguments),
    }


def stream_event_payload(event: StreamEvent) -> dict[str, Any]:
    """把领域 ``StreamEvent`` 一次性转成 UI 订阅回调使用的字典形状。"""

    name, data = _stream_event_body(event.payload)
    return {
        "session_id": event.session_id,
        "run_id": event.run_id,
        "event": name,
        "data": data,
    }


__all__ = [
    "MessagePayload",
    "SessionPayload",
    "ToolCallPayload",
    "message_payload",
    "session_payload",
    "stream_event_payload",
    "suspended_item_payload",
    "suspension_payload",
]
