"""外部子进程 Hook 领域模型与规则。"""

from agent.modules.hooks.domain.models import (
    DEFAULT_HOOK_PRIORITY,
    DEFAULT_HOOK_TIMEOUT_MS,
    HookConfigEntry,
    HookExecutionError,
)

__all__ = [
    "DEFAULT_HOOK_PRIORITY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "HookConfigEntry",
    "HookExecutionError",
]
