"""外部 Hook 模块基础设施包。"""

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

__all__ = [
    "DEFAULT_HOOK_PRIORITY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "HookConfigEntry",
    "HookExecutionError",
    "SubprocessHookContributor",
    "SubprocessHookRunner",
    "load_hook_configs",
]
