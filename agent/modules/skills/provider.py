"""本地 Skill 目录与工具 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.domain.tools import AgentTool
from agent.core.infrastructure.settings import AgentRuntimeSettings
from agent.modules.skills.application.ports import SkillCatalogPort
from agent.modules.skills.infrastructure.catalog import SkillCatalog
from agent.modules.skills.infrastructure.tools.load_skill import LoadSkillTool


class SkillProvider(Provider):
    """提供进程级 Skill 目录与 load_skill 工具；配置来源是 .agent-desk/skills 目录约定。"""

    @provide(scope=Scope.APP)
    def provide_skill_catalog(self, settings: AgentRuntimeSettings) -> SkillCatalogPort:
        """从 workspace 根（缺省为进程 cwd）逐级向上发现 Skill 并加载。"""

        start = settings.workspace_start
        return SkillCatalog.from_root(start)

    @provide(scope=Scope.APP)
    def provide_load_skill_tool(self, catalog: SkillCatalogPort) -> AgentTool:
        return LoadSkillTool(catalog)


__all__ = ["SkillProvider"]
