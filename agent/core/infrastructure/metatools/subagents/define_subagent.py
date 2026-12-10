"""固定 ``define_subagent`` Meta Tool。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.services.session_service import SessionService
from agent.core.domain.multi_agent import RESERVED_AGENT_NAMES
from agent.core.domain.tools import (
    DEFAULT_SUBAGENT_TOOL_NAMES,
    MAIN_AGENT_ONLY_TOOL_NAMES,
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
    ok_result,
)
from agent.core.infrastructure.metatools.shell import (
    CANCEL_BACKGROUND_DEFINITION,
    RUN_BACKGROUND_DEFINITION,
)
from agent.core.infrastructure.metatools.subagents.send_message import SEND_MESSAGE_DEFINITION
from agent.core.infrastructure.metatools.workspace import (
    EDIT_FILE_DEFINITION,
    READ_FILE_DEFINITION,
)
from agent.modules.mcp.infrastructure.tools.execute_mcp import EXECUTE_MCP_DEFINITION
from agent.modules.mcp.infrastructure.tools.list_mcp import LIST_MCP_DEFINITION
from agent.modules.mcp.infrastructure.tools.load_mcp import LOAD_MCP_DEFINITION
from agent.modules.skills.infrastructure.tools.load_skill import LOAD_SKILL_DEFINITION

GRANT_TOOL_DEFINITIONS: dict[str, ToolMetadata] = {
    "read_file": READ_FILE_DEFINITION,
    "edit_file": EDIT_FILE_DEFINITION,
    "list_mcp": LIST_MCP_DEFINITION,
    "load_mcp": LOAD_MCP_DEFINITION,
    "execute_mcp": EXECUTE_MCP_DEFINITION,
    "load_skill": LOAD_SKILL_DEFINITION,
    "run_background": RUN_BACKGROUND_DEFINITION,
    "cancel_background": CANCEL_BACKGROUND_DEFINITION,
    "send_message": SEND_MESSAGE_DEFINITION,
}

# 这些是主控专用工具，子代理一律不许拿到。
FORBIDDEN_SUBAGENT_TOOLS = MAIN_AGENT_ONLY_TOOL_NAMES


def _build_allowed_tools_description() -> str:
    """从 worker 工具定义生成 allowed_tools 的描述，保持与定义单一来源同步。"""

    choices = "; ".join(
        f"'{name}' ({definition.description})"
        for name, definition in GRANT_TOOL_DEFINITIONS.items()
    )
    default_grants = ", ".join(f"'{name}'" for name in DEFAULT_SUBAGENT_TOOL_NAMES)
    return (
        "Explicit list of meta tools to grant to this subagent. Choose from: "
        f"{choices}. "
        f"Omit this field or pass an empty list to grant only {default_grants}: "
        "that is the default, and it guarantees the subagent can report back "
        "to 'main_agent'. define_subagent and list_subagents are main-agent-only "
        "and can never be granted to a subagent."
    )


DEFINE_SUBAGENT_DEFINITION = ToolMetadata(
    name="define_subagent",
    description=(
        "Define and dynamically register a specialized subagent with custom system prompt, "
        "persona, and authorized tool/MCP capabilities. Once defined, send tasks to it "
        "using send_message."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "pattern": "^[a-zA-Z0-9_-]+$",
                "description": (
                    "Unique identifier/name of the subagent (e.g. 'coder', 'researcher')."
                ),
            },
            "description": {
                "type": "string",
                "description": "Brief description of the subagent's role and expertise.",
            },
            "system_prompt": {
                "type": "string",
                "description": (
                    "The dedicated system prompt / persona instructions for this subagent."
                ),
            },
            "allowed_tools": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": list(GRANT_TOOL_DEFINITIONS),
                },
                "description": _build_allowed_tools_description(),
            },
        },
        "required": ["name", "description", "system_prompt"],
        "additionalProperties": False,
    },
)


SUBAGENT_SYSTEM_PROMPT_TEMPLATE = """<reporting_contract>
You are subagent '{agent_name}' in a star topology coordinated by 'main_agent'.

- Plain text replies reach NOBODY. While your run is still going, the ONLY
  way to communicate with 'main_agent' is the 'send_message' tool with
  recipient='main_agent'.
- As soon as the task outcome exists (or a finding is worth sharing), call
  send_message(recipient='main_agent', ...) with the complete result, then
  end your turn. Never "report" by writing assistant text alone.
- Replies from 'main_agent' arrive later as new incoming messages in this
  session.
- Peer-to-peer messaging with other subagents is prohibited; all coordination
  goes through 'main_agent'.
</reporting_contract>

{raw_system_prompt}

<role_description>
Role: {description}
</role_description>

<authorized_meta_tools>
You have been granted access to the following Meta Tools:
{granted_tools_desc}
You MUST only call the tools granted above to accomplish your assigned tasks.
</authorized_meta_tools>"""


class DefineSubagentTool(AgentTool):
    """动态创建子智能体会话的 Meta Tool。

    子会话标题固定为 ``{主会话id}_subagent_{name}``，运行时按该格式把
    收件人裸名解析到子会话，因此创建会话即完成注册，无需额外的内存表。
    标题锚定在不可变的会话 ID 上，主会话改名不影响路由。
    """

    def __init__(
        self,
        *,
        session_service: SessionService,
        definition: ToolMetadata = DEFINE_SUBAGENT_DEFINITION,
    ) -> None:
        self._session_service = session_service
        self._definition = definition

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolResult:
        agent_name = str(arguments["name"])

        # 保留名是 schema 未表达的授权策略：main_agent 可伪造主控身份绕过
        # 星形约束，user 会污染消息来源判定。
        if agent_name in RESERVED_AGENT_NAMES:
            return error_result(
                "reserved_name",
                f"Subagent name '{agent_name}' is reserved. "
                "Please choose a different name.",
            )

        description = str(arguments.get("description", "")).strip()
        raw_system_prompt = str(arguments.get("system_prompt", "")).strip()

        # 省略或空列表一律回退到默认白名单：子代理至少要有向主控回报的
        # 通道（send_message），否则会静默造出完全无法沟通的哑巴子代理。
        allowed_tools: tuple[str, ...] = tuple(arguments.get("allowed_tools") or ())
        if not allowed_tools:
            allowed_tools = DEFAULT_SUBAGENT_TOOL_NAMES

        # 主控专用工具禁止下放给子代理。当前 allowed_tools 的 enum 恰好不含
        # 这些名字，此检查表达的是授权策略而非类型校验：一旦有人把主控工具
        # 加进可授予集合，星形约束不能随之失守。
        forbidden = [name for name in allowed_tools if name in FORBIDDEN_SUBAGENT_TOOLS]
        if forbidden:
            return error_result(
                "main_agent_only_tools",
                "Subagents cannot be granted these main-agent-only tools: "
                f"{', '.join(forbidden)}. "
                "Only the main agent may use them.",
            )

        # 未知工具名直接拒绝：放行会被 registry 静默丢弃，主控以为授权成功、
        # 子代理实际拿不到能力，且全程无任何报错。会话也可经 HTTP 直接指定
        # allowed_tools，那条路径不经过本工具的 schema，故此处仍需自守。
        unknown = [name for name in allowed_tools if name not in GRANT_TOOL_DEFINITIONS]
        if unknown:
            return error_result(
                "unknown_tools",
                f"Unknown tools cannot be granted: {', '.join(unknown)}. "
                "Valid choices: "
                f"{', '.join(GRANT_TOOL_DEFINITIONS)}.",
            )

        # 所有者会话即调用者会话：define_subagent 是主控专用工具，
        # caller_session_id 就是主会话。查询失败必须显式上报；吞掉异常会在
        # 所有者会话不存在时继续创建出无法归属的孤儿会话。
        try:
            await self._session_service.get(context.caller_session_id)
        except Exception as exc:
            return error_result(
                "owner_session_unavailable",
                "Could not load owner session "
                f"'{context.caller_session_id}' to define subagent "
                f"'{agent_name}': {exc}",
            )

        sub_title = f"{context.caller_session_id}_subagent_{agent_name}"

        granted_tools_desc = "\n".join(
            f"- {name}: {GRANT_TOOL_DEFINITIONS[name].description}"
            for name in allowed_tools
        )

        system_prompt = SUBAGENT_SYSTEM_PROMPT_TEMPLATE.format_map(
            {
                "raw_system_prompt": raw_system_prompt,
                "description": description,
                "agent_name": agent_name,
                "granted_tools_desc": granted_tools_desc,
            }
        )

        session = await self._session_service.create(
            title=sub_title,
            main_session_id=context.caller_session_id,
            allowed_tools=allowed_tools,
            custom_system_prompt=system_prompt,
        )

        return ok_result(
            {
                "agent_name": agent_name,
                "session_id": session.id,
                "message": (
                    f"Subagent '{agent_name}' successfully registered "
                    f"(session_id: '{session.id}'). You can now assign tasks to it "
                    f"using send_message(recipient='{agent_name}', message=...)."
                ),
            }
        )


__all__ = ["DEFINE_SUBAGENT_DEFINITION", "DefineSubagentTool"]
