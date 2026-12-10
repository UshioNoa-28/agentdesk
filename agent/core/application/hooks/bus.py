"""Hook 总线与模块贡献者协议。"""

from __future__ import annotations

from bisect import insort
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    BeforeModelHookContext,
    BeforeToolHookContext,
    HookContext,
    HookStage,
    OnStopHookContext,
    TurnEndHookContext,
)

ContextT = TypeVar("ContextT", bound=HookContext)
HookHandler = Callable[[ContextT], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class HookEntry:
    """已注册到 HookBus 的单个生命周期阶段条目。"""

    stage: HookStage
    handler: Callable[[Any], Awaitable[None]]
    priority: int
    order: int
    name: str | None = None


class HookContributor(Protocol):
    """任何向 HookBus 挂载扩展逻辑的模块都实现此协议。"""

    def register(self, bus: HookBus) -> None: ...


class HookBus:
    """覆盖 6 个生命周期阶段的异步 Hook 总线。"""

    def __init__(self) -> None:
        self._entries: dict[HookStage, list[HookEntry]] = {stage: [] for stage in HookStage}
        self._seq = 0

    def register(
        self,
        stage: HookStage | str,
        handler: Callable[[Any], Awaitable[None]],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        """按阶段与优先级注册异步 Hook 处理函数。"""

        normalized = HookStage(stage)
        entry = HookEntry(
            stage=normalized,
            handler=handler,
            priority=priority,
            order=self._seq,
            name=name or getattr(handler, "__qualname__", None) or repr(handler),
        )
        self._seq += 1
        bucket = self._entries[normalized]
        insort(bucket, entry, key=lambda item: (item.priority, item.order))

    def before_model(
        self,
        handler: HookHandler[BeforeModelHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.BEFORE_MODEL, handler, priority=priority, name=name)

    def after_model(
        self,
        handler: HookHandler[AfterModelHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.AFTER_MODEL, handler, priority=priority, name=name)

    def before_tool(
        self,
        handler: HookHandler[BeforeToolHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.BEFORE_TOOL, handler, priority=priority, name=name)

    def after_tool(
        self,
        handler: HookHandler[AfterToolHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.AFTER_TOOL, handler, priority=priority, name=name)

    def on_stop(
        self,
        handler: HookHandler[OnStopHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.ON_STOP, handler, priority=priority, name=name)

    def turn_end(
        self,
        handler: HookHandler[TurnEndHookContext],
        *,
        priority: int = 100,
        name: str | None = None,
    ) -> None:
        self.register(HookStage.TURN_END, handler, priority=priority, name=name)

    def entries_for(self, stage: HookStage | str) -> tuple[HookEntry, ...]:
        """返回指定阶段已按优先级排好序的 Hook 列表（只读快照）。"""

        return tuple(self._entries[HookStage(stage)])

    def has_hooks(self, stage: HookStage | str) -> bool:
        return bool(self._entries[HookStage(stage)])

    async def run(self, stage: HookStage | str, context: ContextT) -> ContextT:
        """按顺序执行指定阶段的 Hook，遇到 ``stop_propagation`` 立即停止。"""

        normalized = HookStage(stage)
        entries = tuple(self._entries[normalized])
        for entry in entries:
            if context.stop_propagation:
                break
            await entry.handler(context)
        return context


__all__ = [
    "HookBus",
    "HookContributor",
    "HookEntry",
    "HookHandler",
]
