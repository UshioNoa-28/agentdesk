"""``.agent-desk/settings.json`` 发现链与文件读写原语。

发现链沿用 Skill / MCP / model / hooks 的同一链条（``config_search_roots``）：
从 workspace 根（缺省进程 cwd）逐级向上直到主目录。本模块只提供通用骨架——
路径约定、逐层扫描、顶层 JSON 解析、原子写入；各配置段（model、hooks、memory…）
的语义与校验住在使用方自己的模块里，它们复用这里的原语各扫各的层级。

文件缺失是正常状态（等价于该层没有贡献）；坏 JSON / 非对象顶层是错误，
由 ``read_settings_object`` 抛 ``ValueError``，让拼写错误立刻可见。
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

PROJECT_SETTINGS_FILE_NAME = "settings.json"

AGENTDESK_DIR_NAME = ".agent-desk"


def config_search_roots(start: Path, *, home: Path | None = None) -> tuple[Path, ...]:
    """返回按优先级从高到低排列的根"""

    home_dir = Path.home().resolve(strict=False) if home is None else home
    roots: list[Path] = []
    current = start
    while True:
        roots.append(current)
        if current == home_dir:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    if home_dir not in roots:
        roots.append(home_dir)
    return tuple(roots)


def project_settings_path(root: Path) -> Path:
    """返回某一层级的项目配置文件路径。"""

    return root / AGENTDESK_DIR_NAME / PROJECT_SETTINGS_FILE_NAME


def read_settings_object(path: Path) -> dict[str, Any]:
    """解析一个 settings.json 的顶层对象；坏 JSON / 非对象即抛 ``ValueError``。"""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Could not read project settings file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid project settings JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Project settings must be an object: {path}")
    return data


def atomic_write(
    path: Path,
    text: str,
    *,
    preserve_mode: bool = False,
) -> None:
    """同目录唯一临时文件 + fsync + ``os.replace`` 原子写入；文件不存在时会自动创建。"""

    raw = text.encode("utf-8")
    previous_mode: int | None = None
    if preserve_mode:
        try:
            previous_mode = stat.S_IMODE(path.stat().st_mode)
        except OSError:
            previous_mode = None

    temporary_name: str | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".agentdesk-tmp",
            dir=str(path.parent),
        )
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if previous_mode is not None:
            os.chmod(temporary_name, previous_mode)
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


__all__ = [
    "AGENTDESK_DIR_NAME",
    "PROJECT_SETTINGS_FILE_NAME",
    "atomic_write",
    "config_search_roots",
    "project_settings_path",
    "read_settings_object",
]
