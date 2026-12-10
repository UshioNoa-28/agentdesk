"""Agent 进程内运行时的 Dishka 组合根。

按职责把 Core Provider 与各自治 Module Provider 在此处聚合。
"""

from __future__ import annotations

from dishka import Provider

from agent.container.application import ApplicationProvider
from agent.container.hooks import HooksProvider
from agent.container.metatools import MetaToolProvider
from agent.container.model import AgentModelProvider
from agent.container.prompt import PromptProvider
from agent.container.runtime import RuntimeProvider
from agent.container.settings import AgentSettingsProvider
from agent.container.tasks import TasksProvider
from agent.container.tokenizer import TokenizerProvider
from agent.container.workflow import WorkflowProvider
from agent.core.infrastructure.db import DatabaseProvider
from agent.core.infrastructure.settings import StartupConfig
from agent.modules.context.provider import ContextProvider
from agent.modules.hooks.provider import ExternalHooksProvider
from agent.modules.mcp.provider import McpProvider
from agent.modules.memory.provider import MemoryProvider
from agent.modules.sandbox.provider import SandboxProvider
from agent.modules.skills.provider import SkillProvider


def providers(config: StartupConfig | None = None) -> tuple[Provider, ...]:
    """返回 Agent 进程的全部 Core 与 Module Provider。"""

    return (
        DatabaseProvider(),
        AgentSettingsProvider(config if config is not None else StartupConfig.load()),
        TokenizerProvider(),
        McpProvider(),
        SkillProvider(),
        MemoryProvider(),
        AgentModelProvider(),
        PromptProvider(),
        RuntimeProvider(),
        TasksProvider(),
        ApplicationProvider(),
        MetaToolProvider(),
        SandboxProvider(),
        ExternalHooksProvider(),
        HooksProvider(),
        ContextProvider(),
        WorkflowProvider(),
    )


__all__ = ["providers"]
