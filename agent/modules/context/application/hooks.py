"""上下文模块 Hook 贡献者。"""

from __future__ import annotations

from agent.core.application.hooks.bus import HookBus, HookContributor
from agent.core.domain.hooks import BeforeModelHookContext
from agent.modules.context.application.ports import ContextManagerPort


class ContextPreparationHook(HookContributor):
    """在 ``before_model`` 阶段委托 ContextManager 准备并压缩上下文。"""

    def __init__(
        self,
        context_manager: ContextManagerPort,
        *,
        priority: int = 10,
    ) -> None:
        self._context_manager = context_manager
        self._priority = priority

    def register(self, bus: HookBus) -> None:
        bus.before_model(
            self._handle,
            priority=self._priority,
            name="builtin.context_preparation",
        )

    async def _handle(self, context: BeforeModelHookContext) -> None:
        prepared = await self._context_manager.prepare(
            session_id=context.session_id,
            tools=context.tools,
        )
        context.messages = list(prepared)


__all__ = ["ContextPreparationHook"]
