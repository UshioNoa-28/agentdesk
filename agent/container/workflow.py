"""Agent 工作流 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.graph.agent_graph import AgentGraph
from agent.core.application.hooks import HookBus
from agent.core.application.ports.model import AgentModelPort, AgentWorkflow
from agent.core.application.ports.tools import ToolRunner
from agent.core.infrastructure.settings import AgentRuntimeSettings
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.skills.application.ports import SkillCatalogPort


class WorkflowProvider(Provider):
    """提供 LangGraph Agent 工作流。"""

    @provide(scope=Scope.APP)
    def provide_graph(
        self,
        runtime_settings: AgentRuntimeSettings,
        model: AgentModelPort,
        tool_runner: ToolRunner,
        hook_bus: HookBus,
        skill_catalog: SkillCatalogPort,
        mcp_registry: McpRegistryPort,
    ) -> AgentWorkflow:
        """提供 LangGraph 工作流。"""

        return AgentGraph(
            max_turns=runtime_settings.max_turns,
            model=model,
            tool_runner=tool_runner,
            hook_bus=hook_bus,
            skill_catalog=skill_catalog,
            mcp_registry=mcp_registry,
        )


__all__ = ["WorkflowProvider"]
