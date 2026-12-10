"""固定 ``ask_user`` Meta Tool（仅主控可用）。

工具在 ``aexecute`` 内自行决定是否挂起：未携带 ``context.resolution`` 时直接返回
:class:`AskUserRequest` 触发 Suspend；Resume 时凭 ``context.resolution["answer"]`` 返回用户答复。
"""

from __future__ import annotations

from collections.abc import Mapping
from uuid import uuid4

from agent.core.domain.interruption import AskUserRequest
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolOutcome,
    ToolResult,
    error_result,
    ok_result,
)

# 与 CLI 选项框的美观对齐；自由输入永远允许，无需占位选项。
_MIN_OPTIONS = 2
_MAX_OPTIONS = 4

ASK_USER_DEFINITION = ToolMetadata(
    name="ask_user",
    description=(
        "Ask the human user a clarifying question with a few candidate choices "
        "when requirements are genuinely ambiguous and a wrong assumption would "
        "be costly. The user's answer is returned to you directly and you continue "
        "in the same turn. Do not use it for things you can reasonably assume."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "pattern": "\\S",
                "description": "The question to present to the user.",
            },
            "options": {
                "type": "array",
                "minItems": _MIN_OPTIONS,
                "maxItems": _MAX_OPTIONS,
                "uniqueItems": True,
                "items": {"type": "string", "pattern": "\\S"},
                "description": (
                    f"{_MIN_OPTIONS}-{_MAX_OPTIONS} distinct short choices. Free-form "
                    "answers are always possible on the client, so do not add filler "
                    "options like 'other'."
                ),
            },
            "recommended": {
                "type": "string",
                "description": "One of the provided options, highlighted as recommended.",
            },
        },
        "required": ["question", "options"],
        "additionalProperties": False,
    },
)


def _normalize_arguments(
    arguments: Mapping[str, object],
) -> tuple[str, tuple[str, ...], str | None] | ToolResult:
    question = str(arguments["question"]).strip()
    options = tuple(str(option).strip() for option in arguments["options"])

    recommended = arguments.get("recommended")
    if recommended is not None:
        # 跨字段规则，schema 无法表达：推荐项必须是给出的选项之一。
        recommended_text = str(recommended).strip()
        if recommended_text not in options:
            return error_result(
                "invalid_arguments",
                "recommended must be one of the provided options: "
                + ", ".join(f"'{option}'" for option in options),
            )
        return question, options, recommended_text
    return question, options, None


class AskUserTool(AgentTool):
    """向用户发起带选项的澄清提问（未决时返回 ``AskUserRequest``，恢复时返回答复）。"""

    @property
    def definition(self) -> ToolMetadata:
        return ASK_USER_DEFINITION

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolOutcome:
        if context.resolution is not None:
            return ok_result({"answer": str(context.resolution.get("answer", ""))})
        parsed = _normalize_arguments(arguments)
        if isinstance(parsed, ToolResult):
            return parsed
        question, options, recommended = parsed
        return AskUserRequest(
            interruption_id=str(uuid4()),
            session_id=context.caller_session_id,
            question=question,
            options=options,
            recommended=recommended,
        )


__all__ = ["ASK_USER_DEFINITION", "AskUserTool"]
