"""核心 Meta Tool 组合 Provider（业务模块工具由各自模块 Provider 贡献并经 collect 聚合）。"""

from __future__ import annotations

from dishka import Provider, Scope, collect, provide

from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.tasks import BackgroundTaskPort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.session_service import SessionService
from agent.core.domain.tools import AgentTool
from agent.core.infrastructure.metatools import MetaToolRegistry
from agent.core.infrastructure.metatools.interaction.ask_user import AskUserTool
from agent.core.infrastructure.metatools.shell import (
    CancelBackgroundTool,
    RunBackgroundTool,
)
from agent.core.infrastructure.metatools.shell.bash import BashTool
from agent.core.infrastructure.metatools.subagents.define_subagent import DefineSubagentTool
from agent.core.infrastructure.metatools.subagents.list_subagents import ListSubagentsTool
from agent.core.infrastructure.metatools.subagents.send_message import SendMessageTool
from agent.core.infrastructure.metatools.workspace import (
    EditFileTool,
    ReadFileTool,
    WorkspaceFileGuard,
)


class MetaToolProvider(Provider):
    """提供核心 AgentTool，并收集来自核心与各模块的 list[AgentTool] 装配到 MetaToolRegistry。"""

    tools = collect(AgentTool, scope=Scope.APP)

    @provide(scope=Scope.APP)
    def provide_workspace_file_guard(self) -> WorkspaceFileGuard:
        return WorkspaceFileGuard()

    @provide(scope=Scope.APP)
    def provide_read_file(self, file_guard: WorkspaceFileGuard) -> AgentTool:
        return ReadFileTool(file_guard=file_guard)

    @provide(scope=Scope.APP)
    def provide_edit_file(self, file_guard: WorkspaceFileGuard) -> AgentTool:
        return EditFileTool(file_guard=file_guard)

    @provide(scope=Scope.APP)
    def provide_bash(self) -> AgentTool:
        return BashTool()

    @provide(scope=Scope.APP)
    def provide_define_subagent(self, session_service: SessionService) -> AgentTool:
        return DefineSubagentTool(session_service=session_service)

    @provide(scope=Scope.APP)
    def provide_send_message(
        self,
        bus: AgentMessageBusPort,
        session_service: SessionService,
    ) -> AgentTool:
        return SendMessageTool(bus=bus, session_service=session_service)

    @provide(scope=Scope.APP)
    def provide_list_subagents(
        self,
        session_service: SessionService,
        bus: AgentMessageBusPort,
    ) -> AgentTool:
        return ListSubagentsTool(
            session_service=session_service,
            bus=bus,
        )

    @provide(scope=Scope.APP)
    def provide_run_background(self, manager: BackgroundTaskPort) -> AgentTool:
        return RunBackgroundTool(manager)

    @provide(scope=Scope.APP)
    def provide_cancel_background(self, manager: BackgroundTaskPort) -> AgentTool:
        return CancelBackgroundTool(manager)

    @provide(scope=Scope.APP)
    def provide_ask_user(self) -> AgentTool:
        return AskUserTool()

    @provide(scope=Scope.APP)
    def provide_meta_tool_registry(
        self,
        tools: list[AgentTool],
    ) -> MetaToolRegistryPort:
        return MetaToolRegistry(tools)


__all__ = ["MetaToolProvider"]
