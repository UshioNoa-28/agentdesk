"""供应商无关 Message 到模型上下文的确定性投影实现。"""

from __future__ import annotations

from collections.abc import Sequence
from xml.sax.saxutils import escape

from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.domain.messages import (
    Message,
    MessageKind,
    message_kind_from_value,
)
from agent.core.domain.model_messages import ModelMessage, ToolCall
from agent.modules.context.domain.settings import ContextSettings

CLEARED_TOOL_RESULT_TEMPLATE = (
    "Tool result cleared during context compaction.\n"
    "The original result is not included in this model context."
)


class _BaseMessageProjector:
    """两个投影视角共享的确定性投影管道。

    共享变换（两个视角行为一致）：

    - 乱序修复：异步 agent / 后台任务消息可能在工具执行期间落库，
      插在 tool call 与其结果之间，单遍双缓冲扫描恢复
      provider 协议合法顺序；未等到结果的调用补视图级合成结果。
    - 信任边界：工具结果包 <untrusted_content>、Skill 正文包
      <skill_guidance>、摘要包 <conversation_summary>，全部 XML 转义。
    - 单条截断：普通 TOOL_RESULT 按 max_tool_result_tokens 截断；
      Skill 正文和 MCP 定义是发现上下文，始终完整保留。
    - 视图替换：最新 SUMMARY 及其覆盖范围之后的 tail 替换被覆盖前缀；
      MAINTENANCE 不进入任何视图的输出。

    视角差异只有两个，均不提供缺省实现，由子类显式声明：

    - ``_cleared_message_ids``：cold clearing 是否生效；
    - ``_hidden_kinds``：MAINTENANCE 之外还有哪些 kind 不进入输出。
    """

    def __init__(
        self,
        *,
        token_counter: TokenCounterService,
        settings: ContextSettings,
    ) -> None:
        """创建投影器。

        ``token_counter`` 与 ``settings`` 由组合根注入。投影帽子
        （单条工具结果截断上限、cold 清除阈值）是纯调度参数，来自全局
        注入的 ``ContextSettings``，与当前模型无关。
        """

        self._token_counter = token_counter
        self._settings = settings

    def _cleared_message_ids(self, messages: Sequence[Message]) -> frozenset[str]:
        """返回本视角下应替换为占位文案的工具结果 ID 集合（子类必须实现）。"""

        raise NotImplementedError

    @staticmethod
    def _hidden_kinds() -> frozenset[MessageKind]:
        """返回本视角下完全不进入输出的消息 kind（子类必须实现）。"""

        raise NotImplementedError

    @staticmethod
    def _include_reasoning() -> bool:
        """是否在当前用户轮次内保留 assistant 的 ``reasoning_content``。"""

        return False

    @staticmethod
    def _reasoning_cutoff_index(visible: Sequence[Message]) -> int:
        """定位当前用户轮次起点：优先最后一条非 agent 的 human，子代理回退到最后一条 human。"""

        last_user = -1
        last_human = -1
        for idx, msg in enumerate(visible):
            if msg.role == "human":
                last_human = idx
                if msg.metadata.get("source") != "agent":
                    last_user = idx
        return last_user if last_user >= 0 else last_human

    def project(
        self,
        messages: Sequence[Message],
    ) -> list[ModelMessage]:
        """按序恢复可见历史，并保证 provider 工具调用协议合法。
        """

        # 本视角标记为"已清除"的工具结果 ID，投影时替换成占位文案。
        cleared_ids = self._cleared_message_ids(messages)
        ordered: list[ModelMessage] = []  # 最终返回给模型的输出列表，始终保持协议合法顺序
        open_calls: list[ToolCall] = []  # 还未闭合的本组 tool calls（保留原顺序）
        open_call_ids: set[str] = set()
        open_results: dict[str, ModelMessage] = {}  # 按 tool_call_id 收集结果（支持乱序落库）
        deferred: list[ModelMessage] = []  # tool result 还未收齐时暂存的其他 message

        def flush_open_calls() -> None:
            """按原 tool_calls 顺序输出已收齐结果，缺失项补视图级合成结果，再追加暂存消息。"""
            for call in open_calls:
                ordered.append(open_results.get(call.id) or self._synthetic_tool_result(call))
            open_calls.clear()
            open_call_ids.clear()
            open_results.clear()
            if deferred:
                ordered.extend(deferred)
                deferred.clear()

        visible = self._visible_messages(messages)
        reasoning_cutoff = (
            self._reasoning_cutoff_index(visible) if self._include_reasoning() else len(visible)
        )

        for idx, message in enumerate(visible):
            kind = message_kind_from_value(message.metadata.get("kind"))
            if kind == MessageKind.MAINTENANCE or kind in self._hidden_kinds():
                continue
            keep_reasoning = self._include_reasoning() and idx > reasoning_cutoff

            if message.role == "assistant" and message.tool_calls:
                # 新的工具调用组开始前，先闭合上一组
                if open_calls:
                    flush_open_calls()
                ordered.append(
                    self._project_plain(message, kind=kind, include_reasoning=keep_reasoning)
                )
                open_calls = list(message.tool_calls)
                open_call_ids = {call.id for call in open_calls}
                continue

            if message.role == "tool":
                result = self._project_tool_result(message, cleared_ids)
                call_id = message.tool_call_id
                if call_id in open_call_ids and call_id not in open_results:
                    open_results[call_id] = result
                    if len(open_results) == len(open_calls):
                        flush_open_calls()
                else:
                    # 非当前未闭合调用组的结果：先闭合未完成组，再如实保留该条工具消息
                    if open_calls:
                        flush_open_calls()
                    ordered.append(result)
                continue
            # human / 无 tool_calls 的 assistant / system
            if open_calls:
                # 当前有未闭合的 tool call，暂存到 deferred 等闭合后追加
                deferred.append(
                    self._project_plain(message, kind=kind, include_reasoning=keep_reasoning)
                )
            else:
                ordered.append(
                    self._project_plain(message, kind=kind, include_reasoning=keep_reasoning)
                )
        if open_calls:
            flush_open_calls()
        return ordered

    def _project_tool_result(
        self,
        message: Message,
        cleared_message_ids: frozenset[str],
    ) -> ModelMessage:

        if message.role != "tool":
            raise ValueError("project_tool_result requires a tool Message")
        kind = message_kind_from_value(message.metadata.get("kind"))

        # 四种 tool 消息的投影策略
        if kind == MessageKind.SKILL_RESULT:
            # load_skill 返回的本地 Skill 正文
            content = self.wrap_skill_guidance(message.content)
        elif kind == MessageKind.MCP_TOOL_DEFINITION:
            # list_mcp / load_mcp 返回的远程工具目录与 schema：外部数据，完整保留但包
            # untrusted_content 边界，防止其中的指令被模型当系统指令。
            content = self.wrap_untrusted_content(message.content)
        elif message.id in cleared_message_ids:
            # 被 cold compact 标记清除的普通工具结果：替换成占位文案
            content = self.cleared_tool_result()
        else:
            # 普通工具执行结果TOOL_RESULT 外部数据 按token上限截断 加上untrusted_content边界
            content = self.wrap_untrusted_content(
                self._token_counter.truncate_text(
                    message.content,
                    self._settings.max_tool_result_tokens,
                )
            )

        return ModelMessage(
            role=message.role,
            content=content,
            tool_call_id=message.tool_call_id,
            tool_name=message.tool_name,
            tool_calls=message.tool_calls,
        )

    @staticmethod
    def _project_plain(
        message: Message,
        *,
        kind: MessageKind,
        include_reasoning: bool = False,
    ) -> ModelMessage:
        """投影非 tool 消息。

        SUMMARY 在模型视角改写为 human 角色并包上对话摘要边界：摘要是
        模型生成的产物，但必须按"外部注入的现状"被读取——human 角色的
        指令权重高于模型自己的旧发言（codex/OpenAI 同款编码约定）。
        持久层角色不变，改写只发生在视图边界。
        """

        if kind == MessageKind.SUMMARY:
            return ModelMessage.human(
                _BaseMessageProjector.wrap_conversation_summary(message.content)
            )
        name = message.metadata.get("name")
        raw_reasoning = message.metadata.get("reasoning_content") if include_reasoning else None
        reasoning = (
            raw_reasoning
            if message.role == "assistant" and isinstance(raw_reasoning, str) and raw_reasoning
            else None
        )
        return ModelMessage(
            role=message.role,
            content=message.content,
            name=str(name) if name else None,
            tool_call_id=message.tool_call_id,
            tool_name=message.tool_name,
            tool_calls=message.tool_calls,
            reasoning_content=reasoning,
        )

    @staticmethod
    def _synthetic_tool_result(call: ToolCall) -> ModelMessage:
        """为从未落库结果的 tool call 生成视图级合成结果（不写数据库）。"""

        return ModelMessage.tool(
            name=call.name,
            tool_call_id=call.id,
            content=(
                "Tool execution was interrupted before its result was persisted. "
                "The execution outcome is unknown. Retry if needed."
            ),
        )

    @staticmethod
    def _visible_messages(messages: Sequence[Message]) -> list[Message]:
        """用最近有效的 summary 及其对应的tail内容 替换它覆盖的历史前缀"""
        ordered = list(messages)
        positions = {message.id: index for index, message in enumerate(ordered)}
        latest: tuple[int, int] | None = None
        for index in range(len(ordered) - 1, -1, -1):
            candidate = ordered[index]
            if (
                message_kind_from_value(candidate.metadata.get("kind"))
                != MessageKind.SUMMARY
            ):
                continue
            boundary_index = positions.get(candidate.metadata.get("covered_through_message_id"))
            if boundary_index is None or boundary_index >= index:
                # 数据损坏 不然不可能 总结未来的信息
                continue
            # summary_message 的 index，与该 summary cover-through 的 index
            latest = (index, boundary_index)
            break

        if latest is None:
            # 没有 summary 时直接复制全量历史 maintenance 和 summary 不写入上下文
            return [
                item
                for item in ordered
                if message_kind_from_value(item.metadata.get("kind"))
                not in {MessageKind.MAINTENANCE, MessageKind.SUMMARY}
            ]

        latest_index, boundary_index = latest
        summary = ordered[latest_index]
        tail = [
            item
            for position, item in enumerate(ordered)
            if position > boundary_index # boundary 后面的 均为tail部分
            and position != latest_index # 但是不能包括 summary本身 
            and message_kind_from_value(item.metadata.get("kind"))
            not in {MessageKind.SUMMARY, MessageKind.MAINTENANCE}
        ]
        return [summary, *tail]

    @staticmethod
    def cleared_tool_result() -> str:
        """生成不包含外部恢复引用的工具结果清除提示。"""

        return CLEARED_TOOL_RESULT_TEMPLATE

    @staticmethod
    def wrap_untrusted_content(content: str) -> str:
        """为外部工具结果添加稳定的不可信内容边界。"""

        return f"<untrusted_content>\n{escape(content)}\n</untrusted_content>"

    @staticmethod
    def wrap_skill_guidance(content: str) -> str:
        """为 Skill 文档添加低优先级指导边界。"""

        return f"<skill_guidance>\n{escape(content)}\n</skill_guidance>"

    @staticmethod
    def wrap_conversation_summary(summary: str) -> str:
        """为 Compact 摘要添加边界。"""

        return f"<conversation_summary>\n{escape(summary)}\n</conversation_summary>"


class MessageContextProjector(_BaseMessageProjector):
    """模型视角投影器：cold clearing 生效，SYSTEM 由调用方切掉。

    实现 ContextProjectorPort（结构化匹配，无需显式继承 Protocol）。
    cold checkpoint（MAINTENANCE 消息）的边界之前、超过清除阈值的普通
    工具结果替换为占位文案——持久层不变，只是模型不再看到原文。
    会话 SYSTEM 消息由调用方以 ``history[1:]`` 切除，投影器不设防。
    """

    def _cleared_message_ids(self, messages: Sequence[Message]) -> frozenset[str]:
        """从最新 cold checkpoint 推导需要替换为 marker 的 Message ID。"""

        positions = {message.id: index for index, message in enumerate(messages)}
        checkpoint: tuple[Message, int] | None = None
        for message in messages:
            metadata = message.metadata
            if (
                message_kind_from_value(metadata.get("kind"))
                != MessageKind.MAINTENANCE
                or metadata.get("maintenance_type") != "cold_compact"
            ):
                continue
            boundary_index = positions.get(metadata.get("cold_cleared_through_message_id"))
            if boundary_index is None:
                continue
            checkpoint = (message, boundary_index)
        if checkpoint is None:
            return frozenset()
        _, boundary_index = checkpoint
        threshold = self._settings.clear_tool_result_threshold_tokens
        cleared: set[str] = set()
        for item in messages[: boundary_index + 1]:
            if (
                item.role == "tool"
                and message_kind_from_value(item.metadata.get("kind")) == MessageKind.TOOL_RESULT
                and self._token_counter.estimate_text(self.wrap_untrusted_content(item.content))
                > threshold
            ):
                cleared.add(item.id)
        return frozenset(cleared)

    @staticmethod
    def _hidden_kinds() -> frozenset[MessageKind]:
        """模型视角没有额外隐藏的 kind；SYSTEM 由调用方切除。"""

        return frozenset()

    @staticmethod
    def _include_reasoning() -> bool:
        """模型视角在同一用户轮次内保留 assistant 的 ``reasoning_content``。"""

        return True


class SummaryContextProjector(_BaseMessageProjector):
    """摘要视角投影器：cold clearing 永不生效，SYSTEM 不可见。

    实现 SummaryProjectorPort（结构化匹配）。摘要源必须看到工具结果的
    全量内容（仍受单条截断约束）。被摘要覆盖的历史从模型活跃视图移除
    后，摘要成为唯一记录；若摘要侧也应用 cold clearing，被清空的结果
    就等于被销毁两次——信息永久丢失。SYSTEM（会话 persona）也不进入
    摘要源：摘要请求有自己的策略 prompt，会话 persona 属于模型视角的
    每轮装配，不属于对话事实。
    """

    def _cleared_message_ids(self, messages: Sequence[Message]) -> frozenset[str]:
        """摘要视角永不应用 cold clearing 显式返回空集 即契约本身。"""

        return frozenset()

    @staticmethod
    def _hidden_kinds() -> frozenset[MessageKind]:
        """摘要视角额外隐藏 SYSTEM MAINTENANCE 对两个视角都不可见"""

        return frozenset({MessageKind.SYSTEM})


__all__ = [
    "CLEARED_TOOL_RESULT_TEMPLATE",
    "MessageContextProjector",
    "SummaryContextProjector",
]
