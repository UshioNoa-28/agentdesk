"""prompt 策略基础设施 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.infrastructure.prompt import PromptBuilder
from agent.modules.context.application.ports import SummaryPromptPort, SystemPromptPort
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.memory.application.ports import MemoryPromptPort
from agent.modules.skills.application.ports import SkillCatalogPort


class PromptProvider(Provider):
    """提供进程级 PromptBuilder；MCP/Skill 清单每次 build 时现读。"""

    @provide(scope=Scope.APP)
    def provide_prompt_builder(
        self,
        mcp_registry: McpRegistryPort,
        skill_catalog: SkillCatalogPort,
    ) -> PromptBuilder:
        return PromptBuilder(mcp_registry=mcp_registry, skill_catalog=skill_catalog)

    @provide(scope=Scope.APP)
    def provide_system_prompt_port(self, builder: PromptBuilder) -> SystemPromptPort:
        return builder

    @provide(scope=Scope.APP)
    def provide_summary_prompt_port(self, builder: PromptBuilder) -> SummaryPromptPort:
        return builder

    @provide(scope=Scope.APP)
    def provide_memory_prompt_port(self, builder: PromptBuilder) -> MemoryPromptPort:
        return builder


__all__ = ["PromptProvider"]
