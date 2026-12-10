"""外部子进程 Hook 领域实体与异常。"""

from __future__ import annotations

from dataclasses import dataclass

from agent.core.domain.hooks import HookStage

DEFAULT_HOOK_PRIORITY = 500
DEFAULT_HOOK_TIMEOUT_MS = 10_000


class HookExecutionError(RuntimeError):
    """外部 Hook 子进程执行失败、超时或返回非法响应时抛出，直接终止流程。"""


@dataclass(slots=True, frozen=True)
class HookConfigEntry:
    """一条外部子进程 Hook 规则配置。"""

    stage: HookStage
    command: str | tuple[str, ...]
    matcher: str | None = None
    timeout_ms: int = DEFAULT_HOOK_TIMEOUT_MS
    priority: int = DEFAULT_HOOK_PRIORITY
    name: str | None = None


__all__ = [
    "DEFAULT_HOOK_PRIORITY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "HookConfigEntry",
    "HookExecutionError",
]
