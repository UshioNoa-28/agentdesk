"""Linux Bubblewrap 沙箱模块 Dishka Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.ports.tools import ToolRunner
from agent.core.infrastructure.settings import StartupConfig
from agent.modules.sandbox.infrastructure.bwrap import BubblewrapSandbox


class SandboxProvider(Provider):
    """装配 ``BubblewrapSandbox``，并直接作为 ``ToolRunner`` 提供给工作流。"""

    @provide(scope=Scope.APP)
    def provide_sandbox(
        self,
        startup: StartupConfig,
    ) -> BubblewrapSandbox:
        return BubblewrapSandbox(
            workspace_root=startup.runtime.workspace_start,
            home=startup.home,
        )

    @provide(scope=Scope.APP)
    def provide_tool_runner(self, sandbox: BubblewrapSandbox) -> ToolRunner:
        return sandbox


__all__ = ["SandboxProvider"]
