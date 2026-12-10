"""``.agent-desk/settings.json`` 中 ``sandbox`` 配置段的读取与原子持久化。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.core.infrastructure.project_settings import (
    atomic_write,
    config_search_roots,
    project_settings_path,
    read_settings_object,
)
from agent.modules.sandbox.domain.models import (
    DEFAULT_READONLY_PATHS,
    SandboxConfig,
    SandboxGrant,
    SandboxMode,
)


def load_sandbox_config(
    workspace_root: Path,
    *,
    home: Path | None = None,
) -> SandboxConfig:
    """沿发现链（home → 父目录 → workspace）合并读取 ``sandbox`` 段；近层级优先。"""

    resolved_ws = workspace_root.expanduser().resolve(strict=False)
    roots = tuple(reversed(config_search_roots(resolved_ws, home=home)))

    mode = SandboxMode.DEFAULT
    network = False
    writable_paths: list[str] = []
    readonly_paths: tuple[str, ...] = DEFAULT_READONLY_PATHS
    allowed_mcps: list[str] = []

    for root in roots:
        path = project_settings_path(root)
        if not path.is_file():
            continue
        raw = read_settings_object(path)
        section = raw.get("sandbox")
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ValueError(f"'sandbox' section must be an object: {path}")

        if "mode" in section:
            raw_mode = section["mode"]
            if not isinstance(raw_mode, str):
                raise ValueError(f"'sandbox.mode' must be a string: {path}")
            try:
                mode = SandboxMode(raw_mode.strip().lower())
            except ValueError as exc:
                allowed = ", ".join(m.value for m in SandboxMode)
                raise ValueError(
                    f"Invalid 'sandbox.mode' {raw_mode!r} in {path}; expected one of: {allowed}"
                ) from exc

        if "network" in section:
            value = section["network"]
            if not isinstance(value, bool):
                raise ValueError(f"'sandbox.network' must be a boolean: {path}")
            network = value

        if "writable_paths" in section:
            items = _read_string_list(
                section["writable_paths"], "sandbox.writable_paths", path
            )
            for item in items:
                normalized = _normalize_path_entry(item, base=root)
                if normalized not in writable_paths:
                    writable_paths.append(normalized)

        if "readonly_paths" in section:
            items = _read_string_list(section["readonly_paths"], "sandbox.readonly_paths", path)
            readonly_paths = tuple(dict.fromkeys(items))

        if "allowed_mcps" in section:
            for item in _read_string_list(section["allowed_mcps"], "sandbox.allowed_mcps", path):
                if item not in allowed_mcps:
                    allowed_mcps.append(item)

    return SandboxConfig(
        mode=mode,
        network=network,
        writable_paths=tuple(writable_paths),
        readonly_paths=readonly_paths,
        allowed_mcps=tuple(allowed_mcps),
    )


def persist_sandbox_grant(
    workspace_root: Path,
    current: SandboxConfig,
    grant: SandboxGrant,
) -> SandboxConfig:
    """将 ``Always allow`` 授权增量原子合并到工作区 ``.agent-desk/settings.json``。"""

    if grant.is_empty:
        return current

    resolved_ws = workspace_root.expanduser().resolve(strict=False)
    settings_path = project_settings_path(resolved_ws)
    existing_doc: dict[str, Any] = {}
    if settings_path.is_file():
        existing_doc = read_settings_object(settings_path)

    raw_sandbox = existing_doc.get("sandbox")
    if raw_sandbox is None:
        sandbox_doc: dict[str, Any] = {}
    elif isinstance(raw_sandbox, dict):
        sandbox_doc = dict(raw_sandbox)
    else:
        raise ValueError(f"'sandbox' section must be an object: {settings_path}")

    new_network = current.network or grant.allow_network
    if grant.allow_network:
        sandbox_doc["network"] = True

    writable_list = list(current.writable_paths)
    file_writable = _extract_existing_list(sandbox_doc.get("writable_paths"))
    for raw_path in grant.writable_paths:
        normalized = _normalize_path_entry(raw_path, base=resolved_ws)
        if normalized not in writable_list:
            writable_list.append(normalized)
        if normalized not in file_writable:
            file_writable.append(normalized)
    if grant.writable_paths:
        sandbox_doc["writable_paths"] = file_writable

    mcp_list = list(current.allowed_mcps)
    file_mcps = _extract_existing_list(sandbox_doc.get("allowed_mcps"))
    for server_id in grant.allowed_mcps:
        clean = server_id.strip()
        if clean and clean not in mcp_list:
            mcp_list.append(clean)
        if clean and clean not in file_mcps:
            file_mcps.append(clean)
    if grant.allowed_mcps:
        sandbox_doc["allowed_mcps"] = file_mcps

    existing_doc["sandbox"] = sandbox_doc
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(
        settings_path,
        json.dumps(existing_doc, ensure_ascii=False, indent=2) + "\n",
    )

    return SandboxConfig(
        mode=current.mode,
        network=new_network,
        writable_paths=tuple(writable_list),
        readonly_paths=current.readonly_paths,
        allowed_mcps=tuple(mcp_list),
    )


def _read_string_list(raw: object, field_name: str, path: Path) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise ValueError(f"'{field_name}' must be a list of non-empty strings: {path}")
    return tuple(item.strip() for item in raw)


def _extract_existing_list(raw: object) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def _normalize_path_entry(raw: str, *, base: Path) -> str:
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve(strict=False).as_posix()


__all__ = [
    "load_sandbox_config",
    "persist_sandbox_grant",
]
