"""MCP 连接注册与工具 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.domain.tools import AgentTool
from agent.core.infrastructure.settings import AgentRuntimeSettings
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.mcp.infrastructure.config import McpConfiguration, load_mcp_configuration
from agent.modules.mcp.infrastructure.registry import McpRegistry
from agent.modules.mcp.infrastructure.tools.execute_mcp import ExecuteMcpTool
from agent.modules.mcp.infrastructure.tools.list_mcp import ListMcpTool
from agent.modules.mcp.infrastructure.tools.load_mcp import LoadMcpTool


class McpProvider(Provider):
    """提供 MCP 配置读取、长生命周期 Server 注册表以及 MCP 元工具。"""

    @provide(scope=Scope.APP)
    def provide_mcp_configuration(
        self,
        settings: AgentRuntimeSettings,
    ) -> McpConfiguration:
        """从 workspace 根（缺省为进程 cwd）逐级向上发现 .agent-desk/mcp.json。"""

        start = settings.workspace_start
        return load_mcp_configuration(start)

    @provide(scope=Scope.APP)
    def provide_mcp_registry(
        self,
        configuration: McpConfiguration,
    ) -> McpRegistryPort:
        """根据已经加载的配置建立长生命周期 Server 注册表。"""

        return McpRegistry(configuration.servers)

    @provide(scope=Scope.APP)
    def provide_list_mcp_tool(self, registry: McpRegistryPort) -> AgentTool:
        return ListMcpTool(registry)

    @provide(scope=Scope.APP)
    def provide_load_mcp_tool(self, registry: McpRegistryPort) -> AgentTool:
        return LoadMcpTool(registry)

    @provide(scope=Scope.APP)
    def provide_execute_mcp_tool(self, registry: McpRegistryPort) -> AgentTool:
        return ExecuteMcpTool(registry)


__all__ = ["McpProvider"]
