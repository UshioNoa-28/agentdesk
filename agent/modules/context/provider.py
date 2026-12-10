"""上下文投影、压缩与 Hook 贡献者 Provider。"""

from __future__ import annotations

from dishka import Provider, Scope, provide

from agent.core.application.hooks.bus import HookContributor
from agent.core.application.ports.model import AgentModelPort, CurrentModelProfilePort
from agent.core.application.ports.tools import MetaToolRegistryPort
from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.modules.context.application.compactor import ContextCompactor
from agent.modules.context.application.hooks import ContextPreparationHook
from agent.modules.context.application.manager import ContextManager
from agent.modules.context.application.ports import (
    ContextCompactorPort,
    ContextManagerPort,
    ContextProjectorPort,
    SummaryProjectorPort,
    SummaryPromptPort,
    SystemPromptPort,
)
from agent.modules.context.application.projector import (
    MessageContextProjector,
    SummaryContextProjector,
)
from agent.modules.context.domain.settings import ContextSettings


class ContextProvider(Provider):
    """提供上下文投影、压缩、ContextManager 以及向 HookBus 注册的 ContextPreparationHook。"""

    @provide(scope=Scope.APP)
    def provide_context_settings(self) -> ContextSettings:
        """提供上下文层调度参数：代码内定，不进 settings.json。"""

        return ContextSettings()

    @provide(scope=Scope.APP)
    def provide_context_projector(
        self,
        token_counter_service: TokenCounterService,
        context_settings: ContextSettings,
    ) -> ContextProjectorPort:
        return MessageContextProjector(
            token_counter=token_counter_service,
            settings=context_settings,
        )

    @provide(scope=Scope.APP)
    def provide_summary_projector(
        self,
        token_counter_service: TokenCounterService,
        context_settings: ContextSettings,
    ) -> SummaryProjectorPort:
        return SummaryContextProjector(
            token_counter=token_counter_service,
            settings=context_settings,
        )

    @provide(scope=Scope.APP)
    def provide_context_compactor(
        self,
        projector: ContextProjectorPort,
        summary_projector: SummaryProjectorPort,
        token_counter_service: TokenCounterService,
        model: AgentModelPort,
        model_profile: CurrentModelProfilePort,
        context_settings: ContextSettings,
        prompt_builder: SummaryPromptPort,
    ) -> ContextCompactorPort:
        return ContextCompactor(
            projector=projector,
            summary_projector=summary_projector,
            token_counter=token_counter_service,
            model=model,
            model_profile=model_profile,
            settings=context_settings,
            prompt_builder=prompt_builder,
        )

    @provide(scope=Scope.APP)
    def provide_context_manager(
        self,
        message_service: MessageService,
        projector: ContextProjectorPort,
        compactor: ContextCompactorPort,
        token_counter_service: TokenCounterService,
        model_profile: CurrentModelProfilePort,
        context_settings: ContextSettings,
        session_service: SessionService,
        meta_tools: MetaToolRegistryPort,
        prompt_builder: SystemPromptPort,
    ) -> ContextManagerPort:
        return ContextManager(
            message_service=message_service,
            projector=projector,
            compactor=compactor,
            token_counter=token_counter_service,
            model_profile=model_profile,
            settings=context_settings,
            session_service=session_service,
            meta_tools=meta_tools,
            prompt_builder=prompt_builder,
        )

    @provide(scope=Scope.APP)
    def provide_hook_contributor(
        self,
        context_manager: ContextManagerPort,
    ) -> HookContributor:
        return ContextPreparationHook(context_manager, priority=10)


__all__ = ["ContextProvider"]
