"""Agent 自己拥有的框架无关 Tool 值对象与通用执行环境抽象。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, TypeAlias

from agent.core.domain.interruption import (
    AskUserRequest,
    InterruptionRequest,
    PermissionRequest,
)
from agent.core.domain.messages import MessageKind

ProcessSpawner: TypeAlias = Callable[[str], Awaitable[asyncio.subprocess.Process]]


@dataclass(frozen=True, slots=True)
class ToolMetadata:
    """描述一个 Tool；它不包含脚本执行细节。"""

    name: str
    description: str
    parameters: Mapping[str, object]

    def __post_init__(self) -> None:
        """复制并冻结配置输入，避免一次工作流中的定义被意外修改。"""

        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


@dataclass(frozen=True, slots=True)
class ToolContext:
    """工具执行时的调用上下文。

    携带调用者会话身份与由外层 ``ToolRunner`` 注入的进程启动器 ``spawner``；
    未注入 ``spawner`` 时命令类工具应 fail-closed 报错，绝不静默回退宿主机直跑。
    """

    caller_session_id: str
    spawner: ProcessSpawner | None = None
    resolution: Mapping[str, object] | None = None


class AgentTool(Protocol):
    """Agent Graph 可调用的最小框架无关 Tool 协议。"""

    @property
    def definition(self) -> ToolMetadata:
        """返回模型请求使用的工具定义。"""

        ...

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> "ToolOutcome":
        """接收模型参数与调用上下文，返回工具结果或挂起请求。"""

        ...


@dataclass(frozen=True, slots=True)
class ToolResult:
    """一次工具调用返回给 Agent 的文本和投影语义。"""

    content: str
    kind: MessageKind = MessageKind.TOOL_RESULT

    def __post_init__(self) -> None:
        """把边界输入归一化为 MessageKind，避免运行时混用裸字符串。"""

        if isinstance(self.kind, MessageKind):
            return
        try:
            normalized = MessageKind(self.kind)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported MessageKind for ToolResult: {self.kind!r}") from exc
        object.__setattr__(self, "kind", normalized)


def outcome_payload(
    payload: Mapping[str, object] | None = None,
    *,
    ok: bool = True,
) -> dict[str, object]:
    """把工具载荷套上信封；``ok`` 表示工具是否完成了请求的动作。"""

    data = dict(payload or {})
    data["ok"] = ok
    return data


def error_payload(
    code: str,
    message: str,
    *,
    details: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """构造失败信封载荷；``code`` 供程序判定，``message`` 供模型阅读。"""

    error: dict[str, object] = {"code": code, "message": message}
    if details:
        error["details"] = dict(details)
    return {"ok": False, "error": error}


def ok_result(
    payload: Mapping[str, object] | None = None,
    *,
    ok: bool = True,
    kind: MessageKind = MessageKind.TOOL_RESULT,
) -> ToolResult:
    """把载荷序列化为 ToolResult。"""

    return ToolResult(
        content=json.dumps(
            outcome_payload(payload, ok=ok),
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        kind=kind,
    )


def error_result(
    code: str,
    message: str,
    *,
    details: Mapping[str, object] | None = None,
    kind: MessageKind = MessageKind.TOOL_RESULT,
) -> ToolResult:
    """把失败原因序列化为 ToolResult。"""

    return ToolResult(
        content=json.dumps(
            error_payload(code, message, details=details),
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        kind=kind,
    )


ALL_META_TOOL_NAMES: tuple[str, ...] = (
    "list_mcp",
    "load_mcp",
    "load_skill",
    "execute_mcp",
    "read_file",
    "edit_file",
    "bash",
    "run_background",
    "cancel_background",
    "remember",
    "forget",
    "define_subagent",
    "send_message",
    "list_subagents",
    "ask_user",
)

DEFAULT_SUBAGENT_TOOL_NAMES: tuple[str, ...] = ("send_message",)

MAIN_AGENT_ONLY_TOOL_NAMES: tuple[str, ...] = (
    "define_subagent",
    "list_subagents",
    "ask_user",
)

ToolOutcome: TypeAlias = ToolResult | InterruptionRequest


async def invoke_tool_safely(
    tool: AgentTool,
    arguments: Mapping[str, object],
    *,
    context: ToolContext,
) -> ToolOutcome:
    """安全调用单个工具，将未捕获异常与非法返回值转为结构化错误 ToolResult。"""

    try:
        result = await tool.aexecute(arguments, context=context)
    except Exception as exc:
        return error_result(
            "meta_tool_execution_failed",
            str(exc),
            details={"tool_name": tool.definition.name},
        )
    if not isinstance(result, (ToolResult, PermissionRequest, AskUserRequest)):
        return error_result(
            "invalid_tool_result",
            "Tool returned an invalid result object",
            details={"tool_name": tool.definition.name},
        )
    return result


__all__ = [
    "ALL_META_TOOL_NAMES",
    "DEFAULT_SUBAGENT_TOOL_NAMES",
    "MAIN_AGENT_ONLY_TOOL_NAMES",
    "AgentTool",
    "ProcessSpawner",
    "ToolContext",
    "ToolMetadata",
    "ToolOutcome",
    "ToolResult",
    "error_payload",
    "error_result",
    "invoke_tool_safely",
    "ok_result",
    "outcome_payload",
]
