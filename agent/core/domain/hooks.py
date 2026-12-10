"""Hook 生命周期阶段与强类型上下文领域模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from agent.core.domain.messages import Message
from agent.core.domain.model_messages import ModelMessage, ModelUsage, ToolCall
from agent.core.domain.tools import ToolMetadata, ToolResult


class NamedMetadata(Protocol):
    """模块元数据在 Hook 上下文中的最小结构契约。"""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...


class HookStage(StrEnum):
    """Agent 运行循环与收尾的 6 个生命周期 Hook 阶段。"""

    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    ON_STOP = "on_stop"
    TURN_END = "turn_end"


@dataclass(slots=True)
class BeforeModelHookContext:
    """``before_model`` 阶段上下文：负责准备/改写模型输入或中止本轮调用。"""

    session_id: str
    messages: list[ModelMessage]
    tools: tuple[ToolMetadata, ...]
    turns: int
    scratch: dict[str, object]
    skills: tuple[NamedMetadata, ...] = ()
    mcps: tuple[NamedMetadata, ...] = ()
    is_subagent: bool = False
    append_system_fragments: list[str] = field(default_factory=list)
    abort_reason: str | None = None
    stop_propagation: bool = False

    def abort(self, reason: str, *, stop_propagation: bool = True) -> None:
        """标记中止本轮模型调用，并默认阻断后续同阶段 Hook。"""

        self.abort_reason = reason
        if stop_propagation:
            self.stop_propagation = True


@dataclass(slots=True)
class AfterModelHookContext:
    """``after_model`` 阶段上下文：审查或调整模型响应与待执行工具调用。"""

    session_id: str
    messages: list[ModelMessage]
    assistant_message: ModelMessage
    pending_tool_calls: list[ToolCall]
    turns: int
    scratch: dict[str, object]
    is_subagent: bool = False
    usage: ModelUsage | None = None
    abort_reason: str | None = None
    stop_propagation: bool = False

    def abort(self, reason: str, *, stop_propagation: bool = True) -> None:
        """标记模型输出被拦截，并默认阻断后续同阶段 Hook。"""

        self.abort_reason = reason
        if stop_propagation:
            self.stop_propagation = True


@dataclass(slots=True)
class BeforeToolHookContext:
    """``before_tool`` 阶段上下文：可改参或拦停（``block``），不参与权限审批。"""

    session_id: str
    call: ToolCall
    turns: int
    scratch: dict[str, object]
    is_subagent: bool = False
    blocked: bool = False
    block_reason: str | None = None
    stop_propagation: bool = False

    def block(self, reason: str, *, stop_propagation: bool = True) -> None:
        """拦停本次工具调用，并默认阻断后续同阶段 Hook。"""

        self.blocked = True
        self.block_reason = reason
        if stop_propagation:
            self.stop_propagation = True


@dataclass(slots=True)
class AfterToolHookContext:
    """``after_tool`` 阶段上下文：可读取、脱敏或替换工具执行结果。

    ``run_hooks=False`` 表示本次调用在执行前已被 ``before_tool`` 拦停，
    业务类 Hook 应跳过处理；持久化等基础设施 Hook 仍应照常记录结果。
    """

    session_id: str
    call: ToolCall
    result: ToolResult
    turns: int
    scratch: dict[str, object]
    is_subagent: bool = False
    run_hooks: bool = True
    stop_propagation: bool = False


@dataclass(slots=True)
class OnStopHookContext:
    """``on_stop`` 阶段上下文：模型准备结束循环时触发，可注入纠偏提示打回继续。"""

    session_id: str
    messages: list[ModelMessage]
    assistant_message: ModelMessage | None
    turns: int
    scratch: dict[str, object]
    is_subagent: bool = False
    continue_prompt: str | None = None
    stop_propagation: bool = False

    def request_continue(self, prompt: str, *, stop_propagation: bool = True) -> None:
        """阻止停止，写入纠偏反馈并要求工作流继续下一轮 ``before_model``。"""

        if not prompt.strip():
            raise ValueError("continue_prompt cannot be empty")
        self.continue_prompt = prompt
        if stop_propagation:
            self.stop_propagation = True


@dataclass(slots=True)
class TurnEndHookContext:
    """``turn_end`` 阶段上下文：整次 Agent 运行彻底完成、最终回复确定后触发。"""

    session_id: str
    final_message: Message
    turns: int
    scratch: dict[str, object]
    is_subagent: bool = False
    stop_propagation: bool = False


HookContext = (
    BeforeModelHookContext
    | AfterModelHookContext
    | BeforeToolHookContext
    | AfterToolHookContext
    | OnStopHookContext
    | TurnEndHookContext
)

__all__ = [
    "AfterModelHookContext",
    "AfterToolHookContext",
    "BeforeModelHookContext",
    "BeforeToolHookContext",
    "HookContext",
    "HookStage",
    "NamedMetadata",
    "OnStopHookContext",
    "TurnEndHookContext",
]
