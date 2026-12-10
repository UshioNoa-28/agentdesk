"""Agent 的模型-固定 Meta Tool 异步循环。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence

from jsonschema import ValidationError, validate
from jsonschema.exceptions import SchemaError
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from agent.core.application.hooks import HookBus
from agent.core.application.ports.hooks import MetadataSourcePort
from agent.core.application.ports.model import AgentModelPort, AgentWorkflow
from agent.core.application.ports.runtime.stream import StreamCallback
from agent.core.application.ports.tools import ToolRunner
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    BeforeModelHookContext,
    BeforeToolHookContext,
    HookStage,
    OnStopHookContext,
    TurnEndHookContext,
)
from agent.core.domain.interruption import (
    ResumeContext,
    SuspendedItem,
)
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.model_messages import ModelMessage, ToolCall
from agent.core.domain.multi_agent import MAIN_AGENT_NAME
from agent.core.domain.streaming import AgentStreamEvent, TextDelta, ToolResultEvent
from agent.core.domain.tools import AgentTool, ToolResult, error_result

from .state import AgentState, ExecutedToolCall, PreparedToolCall


class AgentGraphExecutionError(RuntimeError):
    """模型或固定 Meta Tool 循环失败。"""


class AgentGraph(AgentWorkflow):
    """负责模型与 Meta Tool 循环：工具执行委派给 ``ToolRunner``，生命周期经 ``HookBus`` 扩展。"""

    def __init__(
        self,
        *,
        max_turns: int,
        model: AgentModelPort,
        tool_runner: ToolRunner,
        hook_bus: HookBus | None = None,
        skill_catalog: MetadataSourcePort | None = None,
        mcp_registry: MetadataSourcePort | None = None,
    ) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        self._max_turns = max_turns
        self._model = model
        self._tool_runner = tool_runner
        self._hooks = hook_bus if hook_bus is not None else HookBus()
        self._skills = skill_catalog
        self._mcps = mcp_registry
        self._graph = self._build()

    def _build(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("before_model", self._before_model)
        workflow.add_node("model_turn", self._model_turn)
        workflow.add_node("after_model", self._after_model)
        workflow.add_node("before_tool", self._before_tool)
        workflow.add_node("execute_tools", self._execute_tools)
        workflow.add_node("after_tool", self._after_tool)
        workflow.add_node("on_stop", self._on_stop)
        workflow.add_node("turn_end", self._turn_end)

        workflow.add_conditional_edges(
            START,
            self._route_start,
            {"before_model": "before_model", "execute_tools": "execute_tools"},
        )
        workflow.add_edge("before_model", "model_turn")
        workflow.add_edge("model_turn", "after_model")
        workflow.add_conditional_edges(
            "after_model",
            self._route_after_model,
            {"before_tool": "before_tool", "on_stop": "on_stop"},
        )
        workflow.add_edge("before_tool", "execute_tools")
        workflow.add_edge("execute_tools", "after_tool")
        workflow.add_conditional_edges(
            "after_tool",
            self._route_after_tool,
            {"continue": "before_model", "suspend": END},
        )
        workflow.add_conditional_edges(
            "on_stop",
            self._route_on_stop,
            {"continue": "before_model", "finish": "turn_end"},
        )
        workflow.add_edge("turn_end", END)
        return workflow.compile()

    async def _route_start(self, state: AgentState) -> str:
        """正常启动从 before_model 进入；resume 启动直接进入 execute_tools。"""

        if state.resume_resolutions is not None:
            return "execute_tools"
        return "before_model"

    async def _before_model(self, state: AgentState) -> dict[str, object]:
        """模型轮次前置生命周期节点：触发 before_model Hook 并合并续跑/系统提示。"""

        session_id = state.caller_session_id or ""
        tools = tuple(tool.definition for tool in state.tools)
        skills = self._skills.metadata() if self._skills is not None else ()
        mcps = self._mcps.metadata() if self._mcps is not None else ()
        hook_ctx = BeforeModelHookContext(
            session_id=session_id,
            messages=list(state.messages),
            tools=tools,
            turns=state.turns,
            scratch=state.scratch,
            skills=skills,
            mcps=mcps,
            is_subagent=state.is_subagent,
        )
        try:
            await self._hooks.run(HookStage.BEFORE_MODEL, hook_ctx)
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc

        if hook_ctx.abort_reason is not None:
            raise AgentGraphExecutionError(hook_ctx.abort_reason)

        messages = list(hook_ctx.messages)
        for prompt in state.hook_continue_prompts:
            messages.append(ModelMessage.human(prompt))

        extra_fragments = [
            fragment for fragment in hook_ctx.append_system_fragments if fragment
        ]
        if extra_fragments:
            extra_text = "\n\n".join(extra_fragments)
            if messages and messages[0].role == "system":
                messages[0] = ModelMessage.system(f"{messages[0].content}\n\n{extra_text}")
            else:
                messages.insert(0, ModelMessage.system(extra_text))

        return {
            "messages": messages,
            "hook_continue": False,
            "hook_continue_prompts": [],
        }

    async def _model_turn(self, state: AgentState) -> dict[str, object]:
        """调用模型生成 Assistant 回复。"""

        if state.turns >= self._max_turns:
            raise AgentGraphExecutionError(
                f"Agent exceeded max turns: {self._max_turns}"
            )

        messages = list(state.messages)
        try:
            result = await self._model.ainvoke(
                messages=messages,
                tools=tuple(tool.definition for tool in state.tools),
                tool_choice=None,
            )
            messages.append(result.message)
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc

        return {
            "messages": messages,
            "prepared_tool_calls": [
                PreparedToolCall(call=call) for call in result.tool_calls
            ],
            "last_usage": result.usage,
            "turns": state.turns + 1,
        }

    async def _after_model(self, state: AgentState) -> dict[str, object]:
        """模型调用后生命周期节点：触发 after_model Hook（含持久化）并应用工具调用调整。"""

        if not self._hooks.has_hooks(HookStage.AFTER_MODEL):
            return {}
        messages = list(state.messages)
        assistant_message = next(
            (msg for msg in reversed(messages) if msg.role == "assistant"),
            ModelMessage.assistant(content=""),
        )
        hook_ctx = AfterModelHookContext(
            session_id=state.caller_session_id or "",
            messages=messages,
            assistant_message=assistant_message,
            pending_tool_calls=[plan.call for plan in state.prepared_tool_calls],
            turns=state.turns,
            scratch=state.scratch,
            is_subagent=state.is_subagent,
            usage=state.last_usage,
        )
        try:
            await self._hooks.run(HookStage.AFTER_MODEL, hook_ctx)
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc
        if hook_ctx.abort_reason is not None:
            raise AgentGraphExecutionError(hook_ctx.abort_reason)
        return {
            "prepared_tool_calls": [
                PreparedToolCall(call=call) for call in hook_ctx.pending_tool_calls
            ],
        }

    async def _route_after_model(self, state: AgentState) -> str:
        """有待执行工具进入 before_tool，否则进入 on_stop 收尾。"""

        if state.prepared_tool_calls:
            return "before_tool"
        return "on_stop"

    async def _before_tool(self, state: AgentState) -> dict[str, object]:
        """工具执行前生命周期节点：运行 BEFORE_TOOL Hook（改参/拦停）并广播工具调用事件。"""

        prepared = list(state.prepared_tool_calls)
        if not prepared:
            return {}

        if self._hooks.has_hooks(HookStage.BEFORE_TOOL):
            session_id = _caller_session_id(state)
            try:
                for index, plan in enumerate(prepared):
                    before_ctx = BeforeToolHookContext(
                        session_id=session_id,
                        call=plan.call,
                        turns=state.turns,
                        scratch=state.scratch,
                        is_subagent=state.is_subagent,
                    )
                    await self._hooks.run(HookStage.BEFORE_TOOL, before_ctx)
                    prepared[index] = PreparedToolCall(
                        call=before_ctx.call,
                        blocked=before_ctx.blocked,
                        block_reason=before_ctx.block_reason,
                    )
            except AgentGraphExecutionError:
                raise
            except Exception as exc:
                raise AgentGraphExecutionError(str(exc)) from exc

        for plan in prepared:
            _emit_custom_event(plan.call)
        return {"prepared_tool_calls": prepared}

    async def _execute_tools(self, state: AgentState) -> dict[str, object]:
        """并发执行待调工具：已完成项交由 ``after_tool`` 落库，需确认项收集为 ``pending_items``。"""

        prepared_calls = state.prepared_tool_calls
        resolutions = state.resume_resolutions or {}

        async def _run_one(prepared: PreparedToolCall) -> ExecutedToolCall | SuspendedItem:
            if prepared.blocked:
                return ExecutedToolCall(
                    call=prepared.call,
                    result=_error_result(
                        code="hook_blocked",
                        message=(
                            prepared.block_reason
                            or f"Tool call blocked by hook: {prepared.call.name}"
                        ),
                        tool_name=prepared.call.name,
                    ),
                    blocked=True,
                )
            outcome = await self._execute_tool(
                state,
                prepared.call,
                resolution=resolutions.get(prepared.call.id),
            )
            if isinstance(outcome, SuspendedItem):
                return outcome
            return ExecutedToolCall(
                call=prepared.call,
                result=outcome,
                blocked=False,
            )

        try:
            if len(prepared_calls) == 1:
                outcomes = [await _run_one(prepared_calls[0])]
            else:
                outcomes = list(
                    await asyncio.gather(*(_run_one(prepared) for prepared in prepared_calls))
                )
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc

        return {
            "executed_tools": [item for item in outcomes if isinstance(item, ExecutedToolCall)],
            "pending_items": [item for item in outcomes if isinstance(item, SuspendedItem)],
            "prepared_tool_calls": [],
            "resume_resolutions": None,
        }

    async def _route_after_tool(self, state: AgentState) -> str:
        """存在挂起项时在已完成工具落库后直接走 END，否则继续下一轮模型调用。"""

        if state.pending_items:
            return "suspend"
        return "continue"

    async def _after_tool(self, state: AgentState) -> dict[str, object]:
        """工具执行后生命周期节点：运行 after_tool Hook（含持久化）并发布结果事件。"""

        messages = list(state.messages)
        session_id = state.caller_session_id or ""
        has_after_hooks = self._hooks.has_hooks(HookStage.AFTER_TOOL)
        sent_to_main = state.sent_to_main

        try:
            for item in state.executed_tools:
                result = item.result
                if has_after_hooks:
                    after_ctx = AfterToolHookContext(
                        session_id=session_id,
                        call=item.call,
                        result=result,
                        turns=state.turns,
                        scratch=state.scratch,
                        is_subagent=state.is_subagent,
                        run_hooks=not item.blocked,
                    )
                    await self._hooks.run(HookStage.AFTER_TOOL, after_ctx)
                    result = after_ctx.result

                if _is_report_to_main(item.call, result):
                    sent_to_main = True
                _emit_custom_event(ToolResultEvent(call=item.call, content=result.content))
                messages.append(
                    ModelMessage.tool(
                        name=item.call.name,
                        tool_call_id=item.call.id,
                        content=result.content,
                    )
                )
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc

        return {
            "messages": messages,
            "executed_tools": [],
            "sent_to_main": sent_to_main,
        }

    async def _on_stop(self, state: AgentState) -> dict[str, object]:
        """模型回复完成且无待处理工具调用时的收尾生命周期节点。"""

        if not self._hooks.has_hooks(HookStage.ON_STOP):
            return {"hook_continue": False}
        messages = list(state.messages)
        assistant_message = next(
            (msg for msg in reversed(messages) if msg.role == "assistant"),
            None,
        )
        hook_ctx = OnStopHookContext(
            session_id=state.caller_session_id or "",
            messages=messages,
            assistant_message=assistant_message,
            turns=state.turns,
            scratch=state.scratch,
            is_subagent=state.is_subagent,
        )
        try:
            await self._hooks.run(HookStage.ON_STOP, hook_ctx)
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc

        if hook_ctx.continue_prompt is not None:
            return {
                "hook_continue_prompts": [*state.hook_continue_prompts, hook_ctx.continue_prompt],
                "hook_continue": True,
            }
        return {"hook_continue": False}

    async def _route_on_stop(self, state: AgentState) -> str:
        """on_stop 后的决策路由：若有 Hook 请求纠偏续跑则回到 before_model，否则进入 turn_end。"""

        if state.hook_continue:
            return "continue"
        return "finish"

    async def _turn_end(self, state: AgentState) -> dict[str, object]:
        """整次工作流彻底结束前的收尾节点：触发 turn_end Hook。"""

        if not self._hooks.has_hooks(HookStage.TURN_END):
            return {}
        session_id = state.caller_session_id or ""
        assistant_message = next(
            (msg for msg in reversed(state.messages) if msg.role == "assistant"),
            ModelMessage.assistant(content=""),
        )
        final_message = Message(
            id="ephemeral-turn-end",
            session_id=session_id,
            seq=1,
            role="assistant",
            content=assistant_message.content,
            metadata={"kind": MessageKind.ASSISTANT_ANSWER},
        )
        hook_ctx = TurnEndHookContext(
            session_id=session_id,
            final_message=final_message,
            turns=state.turns,
            scratch=state.scratch,
            is_subagent=state.is_subagent,
        )
        try:
            await self._hooks.run(HookStage.TURN_END, hook_ctx)
        except AgentGraphExecutionError:
            raise
        except Exception as exc:
            raise AgentGraphExecutionError(str(exc)) from exc
        return {}

    async def _execute_tool(
        self,
        state: AgentState,
        call: ToolCall,
        *,
        resolution: Mapping[str, object] | None = None,
    ) -> ToolResult | SuspendedItem:
        """校验参数后，经 ``ToolRunner`` 执行单个固定 Meta Tool（返回结果或挂起项）。"""

        session_id = _caller_session_id(state)

        tools_by_name: dict[str, AgentTool] = {
            tool.definition.name: tool for tool in state.tools
        }
        tool = tools_by_name.get(call.name)
        if tool is None:
            return _error_result(
                code="unknown_meta_tool",
                message=f"Tool is not one of the fixed Meta Tools: {call.name}",
                tool_name=call.name,
            )
        try:
            validate(
                instance=call.arguments,
                schema=dict(tool.definition.parameters),
            )
        except ValidationError as exc:
            return _error_result(
                code="invalid_tool_arguments",
                message=exc.message,
                tool_name=call.name,
            )
        except SchemaError as exc:
            raise AgentGraphExecutionError(
                f"Meta Tool has an invalid argument schema: {call.name}"
            ) from exc

        return await self._tool_runner.run(
            session_id=session_id,
            call=call,
            tool=tool,
            main_session_id=state.main_session_id,
            is_subagent=state.is_subagent,
            resolution=resolution,
        )

    @staticmethod
    def _initial_state(
        *,
        messages: list[ModelMessage],
        tools: Sequence[AgentTool],
        caller_session_id: str | None,
        main_session_id: str | None,
        is_subagent: bool,
        resume_context: ResumeContext | None = None,
    ) -> AgentState:
        if resume_context is None:
            return AgentState(
                messages=list(messages),
                tools=list(tools),
                caller_session_id=caller_session_id,
                main_session_id=main_session_id,
                is_subagent=is_subagent or bool(main_session_id),
            )
        sus = resume_context.suspension
        return AgentState(
            messages=list(messages),
            scratch=dict(sus.scratch),
            prepared_tool_calls=[
                PreparedToolCall(call=item.call) for item in sus.pending_items
            ],
            resume_resolutions=dict(resume_context.resolutions),
            turns=sus.turns,
            tools=list(tools),
            caller_session_id=caller_session_id,
            main_session_id=main_session_id,
            is_subagent=is_subagent or bool(main_session_id),
            sent_to_main=sus.sent_to_main,
        )

    @staticmethod
    def _extract_result(state: Mapping[str, object]) -> dict[str, object]:
        pending = tuple(state.get("pending_items") or ())
        return {
            "status": "suspended" if pending else "completed",
            "pending_items": pending,
            "messages": state.get("messages", []),
            "turns": state.get("turns", 0),
            "scratch": state.get("scratch", {}),
            "sent_to_main": state.get("sent_to_main", False),
        }

    async def ainvoke(
        self,
        *,
        messages: list[ModelMessage],
        tools: Sequence[AgentTool],
        caller_session_id: str | None = None,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resume_context: ResumeContext | None = None,
    ) -> dict[str, object]:
        """运行模型和工具循环；caller_session_id 是工具上下文的唯一会话来源。"""

        state = await self._graph.ainvoke(
            self._initial_state(
                messages=messages,
                tools=tools,
                caller_session_id=caller_session_id,
                main_session_id=main_session_id,
                is_subagent=is_subagent,
                resume_context=resume_context,
            )
        )
        return self._extract_result(state)

    async def astream(
        self,
        *,
        messages: list[ModelMessage],
        tools: Sequence[AgentTool],
        caller_session_id: str | None = None,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resume_context: ResumeContext | None = None,
        on_event: StreamCallback,
    ) -> dict[str, object]:
        """流式运行一次工作流，经 LangGraph messages/custom 流实时回调 ``on_event``。"""

        if not callable(on_event):
            raise ValueError(
                "astream requires a callable on_event callback; use ainvoke for non-streaming runs."
            )

        initial_state = self._initial_state(
            messages=messages,
            tools=tools,
            caller_session_id=caller_session_id,
            main_session_id=main_session_id,
            is_subagent=is_subagent,
            resume_context=resume_context,
        )
        final_state: Mapping[str, object] | None = None
        async for mode, payload in self._graph.astream(
            initial_state,
            stream_mode=["messages", "custom", "values"],
        ):
            if mode == "values":
                final_state = payload
            elif mode == "custom":
                on_event(payload)
            else:
                chunk = payload[0] if isinstance(payload, tuple) else payload
                content = getattr(chunk, "content", "")
                if isinstance(content, str) and content:
                    on_event(TextDelta(content=content))

        if final_state is None:
            raise AgentGraphExecutionError(
                "Agent graph stream finished without state values."
            )
        return self._extract_result(final_state)


def _emit_custom_event(event: AgentStreamEvent) -> None:
    """在 LangGraph 节点内向 custom 流写入工具事件；脱离图上下文（如单测直调节点）时跳过。"""

    try:
        writer = get_stream_writer()
    except RuntimeError:
        return
    writer(event)


def _caller_session_id(state: AgentState) -> str:
    value = state.caller_session_id
    if not isinstance(value, str) or not value.strip():
        raise AgentGraphExecutionError(
            "Tool execution and message persistence require caller_session_id."
        )
    return value


def _is_report_to_main(call: ToolCall, result: ToolResult) -> bool:
    """判断一次 tool call 是否"成功向 main_agent 派发了 send_message"。"""

    if call.arguments.get("recipient") != MAIN_AGENT_NAME:
        return False
    try:
        payload = json.loads(result.content)
    except (TypeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("ok") is True


def _error_result(*, code: str, message: str, tool_name: str) -> ToolResult:
    """把固定 Meta Tool 异常转成模型可读的普通文本结果。"""

    return error_result(code, message, details={"tool_name": tool_name})


__all__ = ["AgentGraph", "AgentGraphExecutionError"]
