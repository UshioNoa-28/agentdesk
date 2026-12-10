"""Agent 工作流节点共享的 dataclass 状态契约。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from agent.core.domain.interruption import SuspendedItem
from agent.core.domain.model_messages import ModelMessage, ModelUsage, ToolCall
from agent.core.domain.tools import AgentTool, ToolResult


@dataclass(slots=True)
class PreparedToolCall:
    """``_before_tool`` 节点产出的单条工具调用预处理计划。"""

    call: ToolCall
    blocked: bool = False
    block_reason: str | None = None


@dataclass(slots=True)
class ExecutedToolCall:
    """``_execute_tools`` 节点产出的单条工具执行结果，交由 ``_after_tool`` 收尾。"""

    call: ToolCall
    result: ToolResult
    blocked: bool = False


@dataclass(slots=True)
class AgentState:
    """一次 Agent 工作流在 LangGraph 节点之间传递的运行时状态。"""

    messages: list[ModelMessage] = field(default_factory=list)
    # Hook 跨节点业务草稿；工作流控制状态使用显式字段，不混入 scratch。
    scratch: dict[str, object] = field(default_factory=dict)
    prepared_tool_calls: list[PreparedToolCall] = field(default_factory=list)
    executed_tools: list[ExecutedToolCall] = field(default_factory=list)
    # ``_execute_tools`` 产出的挂起项；非空时 ``_after_tool`` 收尾后直接跳 ``END``。
    pending_items: list[SuspendedItem] = field(default_factory=list)
    # resume 时注入 {tool_call_id -> reply_payload}；非 None 时 START 直入 execute_tools。
    resume_resolutions: dict[str, Mapping[str, object]] | None = None
    hook_continue: bool = False
    hook_continue_prompts: list[str] = field(default_factory=list)
    turns: int = 0
    last_usage: ModelUsage | None = None
    tools: list[AgentTool] = field(default_factory=list)
    # 触发本次工作流的会话（= 执行者自己的会话），是工具上下文的唯一会话来源。
    caller_session_id: str | None = None
    # 子代理所属的主会话 ID（主控为 None），用于把交互审批路由到主会话流。
    main_session_id: str | None = None
    is_subagent: bool = False
    # 本次运行中是否已成功向 main_agent 派发过 send_message（_after_tool 标记）。
    sent_to_main: bool = False  # 防止 subagent 未向 main agent send_message 汇报


__all__ = ["AgentState", "ExecutedToolCall", "PreparedToolCall"]
