"""Linux 沙箱（Bubblewrap）与统一能力边界的领域模型。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SandboxUnavailableError(RuntimeError):
    """沙箱处于开启状态但宿主机无法启动 ``bwrap`` 时抛出（严格 fail-closed）。"""


class SandboxMode(StrEnum):
    """沙箱运行模式（配置于 ``.agent-desk/settings.json`` 的 ``sandbox.mode``）。

    - ``default``：开启 ``bwrap`` 沙箱（工作区可写、宿主机只读、默认断网），越界或提权时弹窗审批；
    - ``bypass``：旁路模式，不套 ``bwrap`` 也不弹审批，直接在宿主机执行。
    """

    DEFAULT = "default"
    BYPASS = "bypass"


class SandboxRequestMode(StrEnum):
    """单次命令工具调用声明的沙箱提权级别（参考 Codex 三档提权模型）。"""

    DEFAULT = "default"
    EXPANDED = "expanded"
    UNSANDBOXED = "unsandboxed"


@dataclass(frozen=True, slots=True)
class SandboxGrant:
    """一次“沙箱开孔”申请或持久化的增量能力。"""

    allow_network: bool = False
    writable_paths: tuple[str, ...] = ()
    allowed_mcps: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return (
            not self.allow_network
            and not self.writable_paths
            and not self.allowed_mcps
        )


DEFAULT_READONLY_PATHS: tuple[str, ...] = (".agent-desk", ".git/hooks")


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """沙箱与统一工具边界的活配置快照。"""

    mode: SandboxMode = SandboxMode.DEFAULT
    network: bool = False
    writable_paths: tuple[str, ...] = ()
    readonly_paths: tuple[str, ...] = DEFAULT_READONLY_PATHS
    allowed_mcps: tuple[str, ...] = ()


__all__ = [
    "DEFAULT_READONLY_PATHS",
    "SandboxConfig",
    "SandboxGrant",
    "SandboxMode",
    "SandboxRequestMode",
    "SandboxUnavailableError",
]
