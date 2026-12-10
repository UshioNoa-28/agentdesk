"""上下文准备、投影与压缩端口协议。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from agent.core.domain.messages import Message
from agent.core.domain.model_messages import ModelMessage
from agent.core.domain.tools import ToolMetadata
from agent.modules.context.domain.compaction import CompactResult


class SystemPromptPort(Protocol):
    """默认 system prompt 的现拼入口，供 ``ContextManager`` 每轮装配使用。"""

    def build_system_prompt(self, meta_tools: Sequence[ToolMetadata] = ()) -> str: ...


class SummaryPromptPort(Protocol):
    """上下文压缩摘要的一对文本，供 ``ContextCompactor`` 使用。"""

    def build_summary_prompt(self) -> str: ...

    def build_summary_request(self) -> str: ...


class ContextProjectorPort(Protocol):
    """把持久化非 System Message 投影为模型消息的纯应用端口。"""

    def project(
        self,
        messages: Sequence[Message],
    ) -> list[ModelMessage]: ...

    @staticmethod
    def wrap_untrusted_content(content: str) -> str: ...

    @staticmethod
    def wrap_skill_guidance(content: str) -> str: ...

    @staticmethod
    def wrap_conversation_summary(summary: str) -> str: ...


class SummaryProjectorPort(Protocol):
    """把持久化 Message 投影为摘要源消息的纯应用端口。"""

    def project(
        self,
        messages: Sequence[Message],
    ) -> list[ModelMessage]: ...


class ContextCompactorPort(Protocol):
    """从持久化 Message 历史生成 Compact 更新。"""

    def summary_source(
        self,
        history: Sequence[Message],
    ) -> tuple[list[ModelMessage], Message] | None: ...

    def cold_candidate(
        self,
        history: Sequence[Message],
    ) -> Message | None: ...

    async def summary_candidate(
        self,
        source_messages: Sequence[ModelMessage],
        *,
        boundary: Message,
        source_message_count: int,
    ) -> Message: ...


class ContextManagerPort(Protocol):
    """上下文编排与压缩端口。"""

    async def prepare(
        self,
        *,
        session_id: str,
        tools: Sequence[ToolMetadata],
    ) -> list[ModelMessage]: ...

    async def compact_session(
        self,
        session_id: str,
    ) -> CompactResult: ...


__all__ = [
    "ContextCompactorPort",
    "ContextManagerPort",
    "ContextProjectorPort",
    "SummaryProjectorPort",
    "SummaryPromptPort",
    "SystemPromptPort",
]
