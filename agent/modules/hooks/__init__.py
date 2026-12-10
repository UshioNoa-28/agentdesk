"""外部子进程 Hook 模块。"""

from agent.modules.hooks.domain.models import (
    DEFAULT_HOOK_PRIORITY,
    DEFAULT_HOOK_TIMEOUT_MS,
    HookConfigEntry,
    HookExecutionError,
)
from agent.modules.hooks.infrastructure.settings import load_hook_configs
from agent.modules.hooks.infrastructure.subprocess_runner import (
    SubprocessHookContributor,
    SubprocessHookRunner,
)
from agent.modules.hooks.provider import ExternalHooksProvider

__all__ = [
    "DEFAULT_HOOK_PRIORITY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "ExternalHooksProvider",
    "HookConfigEntry",
    "HookExecutionError",
    "SubprocessHookContributor",
    "SubprocessHookRunner",
    "load_hook_configs",
]
