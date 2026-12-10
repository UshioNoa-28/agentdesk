"""外部 Hook 模块 Dishka Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.hooks.bus import HookContributor
from agent.core.infrastructure.settings import AgentRuntimeSettings
from agent.modules.hooks.infrastructure.settings import load_hook_configs
from agent.modules.hooks.infrastructure.subprocess_runner import (
    SubprocessHookContributor,
    SubprocessHookRunner,
)


class ExternalHooksProvider(Provider):
    """APP 作用域预加载外部 Hook 配置与执行器，并作为 HookContributor 注入 HookBus。"""

    @provide(scope=Scope.APP)
    def provide_subprocess_hook_contributor(
        self,
        settings: AgentRuntimeSettings,
    ) -> SubprocessHookContributor:
        entries = load_hook_configs(settings.workspace_start)
        runner = SubprocessHookRunner(cwd=settings.workspace_start)
        return SubprocessHookContributor(entries=entries, runner=runner)

    @provide(scope=Scope.APP)
    def provide_hook_contributor(
        self,
        contributor: SubprocessHookContributor,
    ) -> HookContributor:
        return contributor


__all__ = ["ExternalHooksProvider"]
