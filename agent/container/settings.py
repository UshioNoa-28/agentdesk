"""Agent 私有的窄配置 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.infrastructure.settings import (
    AgentRuntimeSettings,
    DatabaseSettings,
    ObservabilitySettings,
    StartupConfig,
)


class AgentSettingsProvider(Provider):
    """提供 Agent 进程需要的各项运行时配置。"""

    def __init__(self, config: StartupConfig) -> None:
        super().__init__()
        self._config = config

    @provide(scope=Scope.APP)
    def provide_startup_config(self) -> StartupConfig:
        return self._config

    @provide(scope=Scope.APP)
    def provide_database_settings(self) -> DatabaseSettings:
        """提供数据库连接配置（URL 决定方言）。"""

        return self._config.database

    @provide(scope=Scope.APP)
    def provide_observability_settings(self) -> ObservabilitySettings:
        """提供 wire 日志配置。"""

        return self._config.observability

    @provide(scope=Scope.APP)
    def provide_agent_runtime_settings(self) -> AgentRuntimeSettings:
        """提供 Agent 运行时配置：turn/等待超时上限、工作目录根与会话锁目录。"""

        return self._config.runtime


__all__ = ["AgentSettingsProvider"]
