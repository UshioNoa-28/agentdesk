"""Persistent-message driven model context preparation."""

from __future__ import annotations

from collections.abc import Sequence

from agent.core.application.ports.model import CurrentModelProfilePort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.domain.exceptions import (
    ContextCompactionError,
    SystemPromptBudgetError,
)
from agent.core.domain.messages import Message
from agent.core.domain.model_messages import ModelMessage
from agent.core.domain.tools import ToolMetadata
from agent.modules.context.application.ports import (
    ContextCompactorPort,
    ContextManagerPort,
    ContextProjectorPort,
    SystemPromptPort,
)
from agent.modules.context.domain.budget import derive_budget
from agent.modules.context.domain.compaction import CompactResult
from agent.modules.context.domain.settings import ContextSettings


class ContextManager(ContextManagerPort):
    """Project, estimate, compact, persist and re-project one model turn."""

    def __init__(
        self,
        *,
        message_service: MessageService,
        projector: ContextProjectorPort,
        compactor: ContextCompactorPort,
        token_counter: TokenCounterService,
        model_profile: CurrentModelProfilePort,
        settings: ContextSettings,
        session_service: SessionService,
        meta_tools: MetaToolRegistryPort,
        prompt_builder: SystemPromptPort,
    ) -> None:
        self._messages = message_service
        self._projector = projector
        self._compactor = compactor
        self._counter = token_counter
        # 预算锚定当前模型的 ModelProfile：每次 prepare 现取，切换模型后
        # 下一圈循环的水位与硬预算自动跟随，不存在构造期快照。
        # 派生公式收敛在 derive_budget 一处。
        self._model_profile = model_profile
        self._settings = settings
        # 手动压缩路径按会话白名单解析工具定义，使估算口径与自动路径一致：
        # 白名单（授权了哪些名字）来自数据库，名字到定义的映射来自 registry。
        self._session_service = session_service
        self._meta_tools = meta_tools
        # 默认 system prompt 的活配置源：每轮现拼，不读入库快照。
        self._prompt_builder = prompt_builder

    async def _split_system(
        self,
        session_id: str,
        history: Sequence[Message],
        *,
        tools: Sequence[ToolMetadata],
    ) -> tuple[ModelMessage, list[Message]]:
        """装配本轮 system 消息，并返回切掉 system 行之后的对话历史。
        分为 subagent 和 main agent。
        """

        session = await self._session_service.get(session_id)
        if session.main_session_id is not None:
            # subagent 存 system prompt
            return ModelMessage.system(history[0].content), list(history[1:])
        # main agent 现场拼
        system_content = self._prompt_builder.build_system_prompt(tools)
        return ModelMessage.system(system_content), list(history)

    async def _assemble(
        self,
        session_id: str,
        history: Sequence[Message],
        *,
        tools: Sequence[ToolMetadata],
        budget: int,
    ) -> tuple[list[ModelMessage], list[Message], int]:
        """project 并 estimate token数量 返回 projected message original message token_count """
        system_message, dialogue = await self._split_system(session_id, history, tools=tools)
        system_tokens = self._counter.estimate_message(system_message)
        if system_tokens >= budget:
            raise SystemPromptBudgetError(
                f"System prompt alone ({system_tokens} tokens) exceeds "
                f"context budget ({budget} tokens)."
            )

        projected = [system_message, *self._projector.project(dialogue)]
        return projected, dialogue, self._counter.measure_model_request(projected, tools=tools)

    def _estimate(
        self,
        messages: Sequence[ModelMessage],
        *,
        tools: Sequence[ToolMetadata],
    ) -> int:
        """估算模型消息与工具定义的总 token 数。"""

        return self._counter.measure_model_request(messages, tools=tools)

    async def _project_full_history(
        self,
        session_id: str,
        history: Sequence[Message],
        *,
        tools: Sequence[ToolMetadata],
    ) -> list[ModelMessage]:
        """system 消息 + 投影后的对话历史，用于不需要预算校验的路径。"""

        system_message, dialogue = await self._split_system(session_id, history, tools=tools)
        return [system_message, *self._projector.project(dialogue)]

    async def prepare(
        self,
        *,
        session_id: str,
        tools: Sequence[ToolMetadata],
    ) -> list[ModelMessage]:
        raw_history = await self._messages.history(session_id)
        budget = derive_budget(self._model_profile.current_profile(), self._settings)
        projected, dialogue_history, total_tokens = await self._assemble(
            session_id, raw_history, tools=tools, budget=budget.input
        )
        if total_tokens <= budget.compact_threshold:
            return projected

        # 尝试 Cold Compact
        candidate = self._compactor.cold_candidate(dialogue_history)
        if candidate is not None:
            await self._persist_candidate(candidate, session_id=session_id)
            projected_after_cold = await self._reread_project(
                session_id, tools=tools, budget=budget.input
            )
            # 冷压缩时间内 本次turn的message的范围可能发生变化 需要重新 找到覆盖的最大的seq
            if self._estimate(projected_after_cold, tools=tools) <= budget.cold_target:
                return projected_after_cold  # 达到token则不再需要summary压缩

        # 尝试 Summary Compact 截断逻辑在 compactor 内部完成
        # 超目标水位时从最老一侧按完整交换截断
        summary_source = self._compactor.summary_source(dialogue_history)
        if summary_source is None:
            raise ContextCompactionError(
                "Context exceeded the compaction threshold, but nothing new "
                "arrived since the last summary checkpoint; there is no "
                "history left to summarize."
            )

        source_messages, boundary = summary_source
        summary = await self._compactor.summary_candidate(
            source_messages,
            boundary=boundary,
            source_message_count=len(source_messages),
        )
        await self._persist_candidate(summary, session_id=session_id)
        # 同样范围可能发生变化 需要重新得到最新的 message
        return await self._reread_project(
            session_id, tools=tools, budget=budget.input
        )

    async def compact_session(
        self,
        session_id: str,
    ) -> CompactResult:
        """手动触发会话上下文压缩（直接调用 Summary 模型生成对话摘要）。"""

        history = await self._messages.history(session_id)
        tools = await self._session_tools(session_id)
        system_message, dialogue_history = await self._split_system(
            session_id, history, tools=tools
        )
        projected_before = [system_message, *self._projector.project(dialogue_history)]
        tokens_before = self._estimate(projected_before, tools=tools)

        # 手动压缩与自动压缩同语义：锚在历史末尾，最近 N 组工具交换受
        # 保护区豁免，截断在 compactor 内部完成。
        summary_source = self._compactor.summary_source(dialogue_history)
        if summary_source is None:
            return CompactResult(
                session_id=session_id,
                status="noop",
                estimated_tokens_before=tokens_before,
                estimated_tokens_after=tokens_before,
                message="No eligible history to summarize.",
            )

        source_messages, boundary = summary_source
        summary = await self._compactor.summary_candidate(
            source_messages,
            boundary=boundary,
            source_message_count=len(source_messages),
        )
        persisted = await self._persist_candidate(summary, session_id=session_id)
        new_history = await self._messages.history(session_id)
        projected_after = await self._project_full_history(session_id, new_history, tools=tools)
        tokens_after = self._estimate(projected_after, tools=tools)
        return CompactResult(
            session_id=session_id,
            status="compacted",
            kind="summary",
            checkpoint_message_id=persisted.id,
            estimated_tokens_before=tokens_before,
            estimated_tokens_after=tokens_after,
            message=(
                "Successfully generated conversation summary covering "
                f"{len(source_messages)} messages."
            ),
        )

    async def _persist_candidate(self, candidate: Message, *, session_id: str) -> Message:
        return await self._messages.add(
            session_id=session_id,
            message=candidate.to_model(),
            metadata=candidate.metadata,
        )

    async def _session_tools(self, session_id: str) -> tuple[ToolMetadata, ...]:
        """按会话工具白名单解析定义：白名单读库，定义来自本地 registry。"""

        session = await self._session_service.get(session_id)
        tools = self._meta_tools.get_tools(session.allowed_tools)
        return tuple(tool.definition for tool in tools)

    async def _reread_project(
        self,
        session_id: str,
        *,
        tools: Sequence[ToolMetadata],
        budget: int,
    ) -> list[ModelMessage]:
        history = await self._messages.history(session_id)
        projected, _, estimated = await self._assemble(
            session_id, history, tools=tools, budget=budget
        )
        if estimated > budget:
            raise ContextCompactionError("Compacted context still exceeds the model input budget.")
        return projected


__all__ = ["ContextManager"]
