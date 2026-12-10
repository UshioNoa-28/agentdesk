"""长期记忆模块 Hook 贡献者。"""

from __future__ import annotations

import asyncio

from agent.core.application.hooks.bus import HookBus, HookContributor
from agent.core.domain.hooks import TurnEndHookContext
from agent.modules.memory.application.consolidator import MemoryConsolidator


class MemoryConsolidationHook(HookContributor):
    """在主代理 ``turn_end`` 阶段后台触发长期记忆整理。"""

    def __init__(
        self,
        consolidator: MemoryConsolidator,
        *,
        priority: int = 200,
    ) -> None:
        self._consolidator = consolidator
        self._priority = priority

    def register(self, bus: HookBus) -> None:
        bus.turn_end(
            self._handle,
            priority=self._priority,
            name="builtin.memory_consolidation",
        )

    async def _handle(self, context: TurnEndHookContext) -> None:
        if context.is_subagent:
            return
        asyncio.create_task(
            self._consolidator.consolidate(session_id=context.session_id)
        )


__all__ = ["MemoryConsolidationHook"]
