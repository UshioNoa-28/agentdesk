"""``.agent-desk/settings.json`` 中 ``hooks`` 配置段的加载与校验。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agent.core.domain.hooks import HookStage
from agent.core.infrastructure.project_settings import (
    config_search_roots,
    project_settings_path,
    read_settings_object,
)
from agent.modules.hooks.domain.models import (
    DEFAULT_HOOK_PRIORITY,
    DEFAULT_HOOK_TIMEOUT_MS,
    HookConfigEntry,
)


def load_hook_configs(
    start: Path,
    *,
    home: Path | None = None,
) -> tuple[HookConfigEntry, ...]:
    """从主目录向工作区逐层扫描 ``settings.json`` 中的 ``hooks`` 配置段。"""

    entries: list[HookConfigEntry] = []
    roots = reversed(
        config_search_roots(start.expanduser().resolve(strict=False), home=home)
    )
    for root in roots:
        path = project_settings_path(root)
        if not path.exists():
            continue
        data = read_settings_object(path)
        entries.extend(_parse_hooks_section(data, path))
    return tuple(entries)


def _parse_hooks_section(data: dict[str, Any], path: Path) -> list[HookConfigEntry]:
    raw_hooks = data.get("hooks")
    if raw_hooks is None:
        return []
    if not isinstance(raw_hooks, dict):
        raise ValueError(f"settings 'hooks' must be an object: {path}")

    entries: list[HookConfigEntry] = []
    for raw_stage, raw_items in raw_hooks.items():
        try:
            stage = HookStage(str(raw_stage))
        except ValueError as exc:
            valid = ", ".join(s.value for s in HookStage)
            raise ValueError(
                f"Unknown hook stage {raw_stage!r} in {path} (expected one of: {valid})"
            ) from exc
        if not isinstance(raw_items, list):
            raise ValueError(f"settings 'hooks.{stage.value}' must be a list: {path}")
        for index, raw_item in enumerate(raw_items):
            entries.append(_parse_hook_entry(stage, raw_item, index=index, path=path))
    return entries


def _parse_hook_entry(
    stage: HookStage,
    raw_item: Any,
    *,
    index: int,
    path: Path,
) -> HookConfigEntry:
    location = f"{path} (hooks.{stage.value}[{index}])"
    if not isinstance(raw_item, dict):
        raise ValueError(f"Hook entry must be an object: {location}")

    raw_command = raw_item.get("command")
    if isinstance(raw_command, str):
        command: str | tuple[str, ...] = raw_command.strip()
        if not command:
            raise ValueError(f"Hook 'command' cannot be empty: {location}")
    elif isinstance(raw_command, list) and raw_command and all(
        isinstance(part, str) and part.strip() for part in raw_command
    ):
        command = tuple(part for part in raw_command)
    else:
        raise ValueError(
            f"Hook 'command' must be a non-empty string or string list: {location}"
        )

    raw_matcher = raw_item.get("matcher")
    matcher: str | None = None
    if raw_matcher is not None:
        if not isinstance(raw_matcher, str) or not raw_matcher.strip():
            raise ValueError(f"Hook 'matcher' must be a non-empty string: {location}")
        try:
            re.compile(raw_matcher)
        except re.error as exc:
            raise ValueError(f"Invalid regex in hook 'matcher': {location}: {exc}") from exc
        matcher = raw_matcher

    raw_timeout = raw_item.get("timeout_ms", DEFAULT_HOOK_TIMEOUT_MS)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int) or raw_timeout <= 0:
        raise ValueError(f"Hook 'timeout_ms' must be a positive integer: {location}")

    raw_priority = raw_item.get("priority", DEFAULT_HOOK_PRIORITY)
    if isinstance(raw_priority, bool) or not isinstance(raw_priority, int):
        raise ValueError(f"Hook 'priority' must be an integer: {location}")

    raw_name = raw_item.get("name")
    name: str | None = None
    if raw_name is not None:
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Hook 'name' must be a non-empty string: {location}")
        name = raw_name.strip()

    return HookConfigEntry(
        stage=stage,
        command=command,
        matcher=matcher,
        timeout_ms=raw_timeout,
        priority=raw_priority,
        name=name,
    )


__all__ = [
    "DEFAULT_HOOK_PRIORITY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "HookConfigEntry",
    "load_hook_configs",
]
