"""Linux Bubblewrap (``bwrap``) 沙箱与工具执行总入口（实现 ``ToolRunner``）。

单阶段 ``run``：
- 普通工具直接执行返回 ``ToolResult``；
- 命中沙箱提权/越界/MCP 且未携带 ``resolution`` 时返回 ``SuspendedItem``；
- 工具自身（如 ``ask_user``）返回交互请求时自动包装为 ``SuspendedItem``；
- Resume 携带 ``resolution`` 时按决策拒绝、持久化 ``allow_always`` 或继续执行。
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

from agent.core.application.ports.tools import ToolRunner
from agent.core.domain.interruption import (
    PermissionRequest,
    SuspendedItem,
)
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.permissions import PermissionDecision
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolOutcome,
    ToolResult,
    error_result,
    invoke_tool_safely,
)
from agent.modules.sandbox.domain.models import (
    SandboxConfig,
    SandboxGrant,
    SandboxMode,
    SandboxRequestMode,
    SandboxUnavailableError,
)
from agent.modules.sandbox.infrastructure.settings import (
    load_sandbox_config,
    persist_sandbox_grant,
)

# 禁止被申请为额外可写挂载的系统敏感根目录。
_FORBIDDEN_WRITABLE_ROOTS: frozenset[str] = frozenset(
    {
        "/",
        "/bin",
        "/boot",
        "/dev",
        "/etc",
        "/lib",
        "/lib64",
        "/proc",
        "/root",
        "/sbin",
        "/sys",
        "/usr",
    }
)

_COMMAND_TOOLS: frozenset[str] = frozenset({"bash", "run_background"})


async def spawn_host_bash(command: str) -> asyncio.subprocess.Process:
    """宿主机直跑 ``bash -c``（仅用于 bypass 模式、已批准的 unsandboxed 与单测）。"""

    return await asyncio.create_subprocess_exec(
        "bash",
        "-c",
        command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=os.name == "posix",
    )


def parse_command_sandbox_args(
    arguments: Mapping[str, object],
) -> tuple[SandboxRequestMode, SandboxGrant | None]:
    """校验并解析命令类工具的沙箱模式与增量能力参数；非法时抛 ``ValueError``。"""

    raw_mode = str(arguments.get("sandbox", SandboxRequestMode.DEFAULT.value)).strip().lower()
    try:
        mode = SandboxRequestMode(raw_mode)
    except ValueError as exc:
        raise ValueError(f"Unsupported sandbox mode: {raw_mode!r}") from exc

    allow_network = bool(arguments.get("allow_network", False))
    raw_paths = arguments.get("extra_writable_paths") or ()
    paths: list[str] = []
    if raw_paths:
        if not isinstance(raw_paths, (list, tuple)):
            raise ValueError("extra_writable_paths must be a list of absolute paths.")
        for entry in raw_paths:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError("extra_writable_paths entries must be non-empty strings.")
            expanded = Path(entry.strip()).expanduser()
            if not expanded.is_absolute():
                raise ValueError(f"extra_writable_paths requires absolute paths: {entry!r}")
            paths.append(expanded.resolve(strict=False).as_posix())

    justification = arguments.get("justification")
    has_justification = isinstance(justification, str) and bool(justification.strip())

    if mode is SandboxRequestMode.DEFAULT:
        if allow_network or paths:
            raise ValueError(
                "allow_network and extra_writable_paths require sandbox='expanded'."
            )
        return mode, None

    if not has_justification:
        raise ValueError(f"justification is required when sandbox='{mode.value}'.")

    if mode is SandboxRequestMode.EXPANDED:
        if not allow_network and not paths:
            raise ValueError(
                "sandbox='expanded' requires allow_network=true or non-empty extra_writable_paths."
            )
        return mode, SandboxGrant(
            allow_network=allow_network,
            writable_paths=tuple(dict.fromkeys(paths)),
        )

    return mode, None


def build_bwrap_argv(
    command: str,
    *,
    workspace_root: Path,
    cwd: Path | None = None,
    config: SandboxConfig,
    mode: SandboxRequestMode = SandboxRequestMode.DEFAULT,
    grant: SandboxGrant | None = None,
    bwrap_bin: str | None = "bwrap",
    workspace_readonly: bool = False,
) -> tuple[str, ...]:
    """根据策略与单次增量能力构造 Linux ``bwrap`` 或裸 ``bash -c`` 完整参数列表。"""

    if config.mode is SandboxMode.BYPASS or mode is SandboxRequestMode.UNSANDBOXED:
        return ("bash", "-c", command)

    if not bwrap_bin or not bwrap_bin.strip():
        raise SandboxUnavailableError(
            "Linux bubblewrap ('bwrap') is not available; install 'bwrap' or set "
            "sandbox.mode='bypass' in .agent-desk/settings.json."
        )

    ws = workspace_root.expanduser().resolve(strict=False)
    effective_cwd = (cwd or ws).expanduser().resolve(strict=False)
    effective_grant = grant if (mode is SandboxRequestMode.EXPANDED and grant is not None) else None
    allow_network = config.network or bool(effective_grant and effective_grant.allow_network)

    argv: list[str] = [
        bwrap_bin,
        "--die-with-parent",
        "--unshare-pid",
        "--ro-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]

    if not allow_network:
        argv.append("--unshare-net")

    if not workspace_readonly:
        writable_mounts: list[Path] = [ws]
        for raw in config.writable_paths:
            writable_mounts.append(_resolve_path(raw, base=ws))
        if effective_grant is not None:
            for raw in effective_grant.writable_paths:
                writable_mounts.append(_resolve_path(raw, base=ws))

        seen_mounts: set[str] = set()
        for target in writable_mounts:
            target_str = target.as_posix()
            if target_str in seen_mounts or not target.exists():
                continue
            seen_mounts.add(target_str)
            argv.extend(["--bind", target_str, target_str])

    # 敏感保护路径始终最后挂载，利用 bwrap 后挂载覆盖前挂载的特性锁死只读。
    for protected in _resolve_readonly_paths(ws, config.readonly_paths):
        if protected.exists():
            p_str = protected.as_posix()
            argv.extend(["--ro-bind", p_str, p_str])

    argv.extend(["--chdir", effective_cwd.as_posix(), "--", "bash", "-c", command])
    return tuple(argv)


def _wrap_outcome(call: ToolCall, outcome: ToolOutcome) -> ToolResult | SuspendedItem:
    if isinstance(outcome, ToolResult):
        return outcome
    return SuspendedItem(call=call, request=outcome)


class BubblewrapSandbox(ToolRunner):
    """Linux ``bwrap`` 沙箱与工具执行总入口（``ToolRunner`` 的唯一生产实现）。"""

    def __init__(
        self,
        *,
        workspace_root: Path,
        config: SandboxConfig | None = None,
        home: Path | None = None,
        bwrap_bin: str | None = None,
    ) -> None:
        self._workspace_root = workspace_root.expanduser().resolve(strict=False)
        self._lock = threading.RLock()
        self._config = (
            config
            if config is not None
            else load_sandbox_config(self._workspace_root, home=home)
        )
        self._bwrap_bin: str | None = (
            bwrap_bin if bwrap_bin is not None else shutil.which("bwrap")
        )

    def policy(self) -> SandboxConfig:
        with self._lock:
            return self._config

    def ensure_available(self) -> None:
        """非 ``bypass`` 模式下校验 ``bwrap`` 可用，缺失时直接 fail-closed 报错。"""

        if self.policy().mode is SandboxMode.BYPASS:
            return
        if not self._bwrap_bin or not self._bwrap_bin.strip():
            raise SandboxUnavailableError(
                "Linux bubblewrap ('bwrap') not found in PATH; install 'bwrap' or set "
                "sandbox.mode='bypass' in .agent-desk/settings.json."
            )

    def persist_grant(self, grant: SandboxGrant) -> SandboxConfig:
        with self._lock:
            updated = persist_sandbox_grant(self._workspace_root, self._config, grant)
            self._config = updated
            return updated

    async def run(
        self,
        *,
        session_id: str,
        call: ToolCall,
        tool: AgentTool,
        main_session_id: str | None = None,
        is_subagent: bool = False,
        resolution: Mapping[str, object] | None = None,
    ) -> ToolResult | SuspendedItem:
        """执行单次工具调用；需确认返回 ``SuspendedItem``，resume 时按 ``resolution`` 处理。"""

        if (
            resolution is not None
            and resolution.get("decision") == PermissionDecision.REJECT.value
        ):
            return error_result(
                "permission_reject",
                f"The user rejected this {call.name} request.",
                details={"tool_name": call.name},
            )

        config = self.policy()
        if config.mode is SandboxMode.BYPASS:
            spawner = spawn_host_bash if call.name in _COMMAND_TOOLS else None
            outcome = await invoke_tool_safely(
                tool,
                call.arguments,
                context=ToolContext(
                    caller_session_id=session_id,
                    spawner=spawner,
                    resolution=resolution,
                ),
            )
            return _wrap_outcome(call, outcome)

        normalized_main = main_session_id.strip() if main_session_id else ""
        subagent = is_subagent or bool(normalized_main)
        approval_session_id = normalized_main or session_id

        verdict = self._check_policy(
            call=call,
            config=config,
            workspace_readonly=subagent,
        )
        if isinstance(verdict, ToolResult):
            return verdict
        if verdict is not None:
            allow_always, grant = verdict
            if resolution is None:
                return SuspendedItem(
                    call=call,
                    request=PermissionRequest(
                        interruption_id=str(uuid4()),
                        session_id=approval_session_id,
                        tool_call_id=call.id,
                        name=call.name,
                        arguments=dict(call.arguments),
                        allow_always=allow_always,
                    ),
                )
            decision = str(resolution.get("decision") or "")
            if decision not in (
                PermissionDecision.ALLOW.value,
                PermissionDecision.ALLOW_ALWAYS.value,
            ):
                return error_result(
                    "permission_reject",
                    f"The user rejected this {call.name} request.",
                    details={"tool_name": call.name},
                )
            if (
                decision == PermissionDecision.ALLOW_ALWAYS.value
                and allow_always
                and grant is not None
                and not grant.is_empty
            ):
                self.persist_grant(grant)

        if call.name in _COMMAND_TOOLS:
            return await self._run_command(
                session_id=session_id,
                call=call,
                tool=tool,
                workspace_readonly=subagent,
            )
        outcome = await invoke_tool_safely(
            tool,
            call.arguments,
            context=ToolContext(caller_session_id=session_id, resolution=resolution),
        )
        return _wrap_outcome(call, outcome)

    def _check_policy(
        self,
        *,
        call: ToolCall,
        config: SandboxConfig,
        workspace_readonly: bool,
    ) -> ToolResult | tuple[bool, SandboxGrant | None] | None:
        """策略判定：返回 ``None`` 放行、``ToolResult`` 硬拒、``(allow_always, grant)`` 需审批。"""

        if call.name in _COMMAND_TOOLS:
            return self._check_command(
                call=call,
                config=config,
                workspace_readonly=workspace_readonly,
            )
        if call.name == "edit_file":
            return self._check_edit_file(call=call, config=config)
        if call.name == "execute_mcp":
            return self._check_execute_mcp(call=call, config=config)
        return None

    def _check_command(
        self,
        *,
        call: ToolCall,
        config: SandboxConfig,
        workspace_readonly: bool,
    ) -> ToolResult | tuple[bool, SandboxGrant | None] | None:
        try:
            mode, grant = parse_command_sandbox_args(call.arguments)
        except ValueError as exc:
            return error_result("sandbox_denied", str(exc), details={"tool_name": call.name})

        if mode is SandboxRequestMode.UNSANDBOXED:
            if workspace_readonly:
                return error_result(
                    "sandbox_denied",
                    (
                        "Subagent shell commands run in read-only workspace mode and "
                        "cannot use sandbox='unsandboxed'; use edit_file for file edits."
                    ),
                    details={"tool_name": call.name},
                )
            return False, None

        if mode is SandboxRequestMode.EXPANDED:
            assert grant is not None
            if workspace_readonly and grant.writable_paths:
                return error_result(
                    "sandbox_denied",
                    (
                        "Subagent shell commands run in read-only workspace mode and cannot "
                        "request extra_writable_paths; use edit_file for file edits."
                    ),
                    details={"tool_name": call.name},
                )
            resolved_paths: list[Path] = []
            for item in grant.writable_paths:
                resolved = _resolve_path(item, base=self._workspace_root)
                if resolved.as_posix() in _FORBIDDEN_WRITABLE_ROOTS:
                    return error_result(
                        "sandbox_denied",
                        f"Refusing to grant writable access to system root: {resolved}",
                        details={"tool_name": call.name},
                    )
                resolved_paths.append(resolved)

            protected = _resolve_readonly_paths(self._workspace_root, config.readonly_paths)
            for target in resolved_paths:
                if any(_is_within(target, p) for p in protected):
                    return error_result(
                        "sandbox_denied",
                        f"Cannot expand sandbox into protected readonly path: {target}",
                        details={"tool_name": call.name},
                    )

            need_network = grant.allow_network and not config.network
            missing_paths = tuple(
                dict.fromkeys(
                    target.as_posix()
                    for target in resolved_paths
                    if not _is_writable(target, self._workspace_root, config)
                )
            )
            missing = SandboxGrant(allow_network=need_network, writable_paths=missing_paths)
            if missing.is_empty:
                return None
            return True, missing

        return None

    def _check_edit_file(
        self,
        *,
        call: ToolCall,
        config: SandboxConfig,
    ) -> ToolResult | tuple[bool, SandboxGrant | None] | None:
        raw_path = call.arguments.get("path")
        if (
            not isinstance(raw_path, str)
            or not raw_path.strip()
            or "\x00" in raw_path
            or not Path(raw_path.strip()).expanduser().is_absolute()
        ):
            return error_result(
                "invalid_tool_arguments",
                "edit_file requires a valid absolute path.",
                details={"tool_name": call.name},
            )

        target = _resolve_path(raw_path, base=self._workspace_root)
        protected = _resolve_readonly_paths(self._workspace_root, config.readonly_paths)
        if any(_is_within(target, p) for p in protected):
            return False, None
        if _is_writable(target, self._workspace_root, config):
            return None

        parent_dir = target.parent.as_posix()
        can_always = parent_dir not in _FORBIDDEN_WRITABLE_ROOTS
        grant = SandboxGrant(writable_paths=(parent_dir,)) if can_always else None
        return can_always, grant

    def _check_execute_mcp(
        self,
        *,
        call: ToolCall,
        config: SandboxConfig,
    ) -> tuple[bool, SandboxGrant | None] | None:
        mcp_id = str(call.arguments.get("mcp") or "").strip()
        if mcp_id and mcp_id in config.allowed_mcps:
            return None
        return bool(mcp_id), (SandboxGrant(allowed_mcps=(mcp_id,)) if mcp_id else None)

    async def _run_command(
        self,
        *,
        session_id: str,
        call: ToolCall,
        tool: AgentTool,
        workspace_readonly: bool,
    ) -> ToolResult | SuspendedItem:
        try:
            mode, grant = parse_command_sandbox_args(call.arguments)
        except ValueError as exc:
            return error_result("sandbox_denied", str(exc), details={"tool_name": call.name})

        if mode is SandboxRequestMode.UNSANDBOXED:
            outcome = await invoke_tool_safely(
                tool,
                call.arguments,
                context=ToolContext(caller_session_id=session_id, spawner=spawn_host_bash),
            )
            return _wrap_outcome(call, outcome)

        try:
            self.ensure_available()
        except SandboxUnavailableError as exc:
            return error_result("sandbox_unavailable", str(exc), details={"tool_name": call.name})

        snapshot = self.policy()

        async def _spawn(command: str) -> asyncio.subprocess.Process:
            argv = build_bwrap_argv(
                command,
                workspace_root=self._workspace_root,
                config=snapshot,
                mode=mode,
                grant=grant,
                bwrap_bin=self._bwrap_bin,
                workspace_readonly=workspace_readonly,
            )
            try:
                return await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=os.name == "posix",
                )
            except OSError as exc:
                raise SandboxUnavailableError(
                    f"Failed to start bubblewrap sandbox ({argv[0]}): {exc}"
                ) from exc

        outcome = await invoke_tool_safely(
            tool,
            call.arguments,
            context=ToolContext(caller_session_id=session_id, spawner=_spawn),
        )
        if isinstance(outcome, ToolResult) and call.name == "bash":
            return _append_sandbox_note_if_failed(
                outcome,
                self._describe_boundary(workspace_readonly=workspace_readonly),
                workspace_readonly=workspace_readonly,
            )
        return _wrap_outcome(call, outcome)

    def _describe_boundary(self, *, workspace_readonly: bool = False) -> str:
        config = self.policy()
        if config.mode is SandboxMode.BYPASS:
            return "mode=bypass"
        net_desc = "enabled" if config.network else "disabled"
        ro_desc = ", ".join(config.readonly_paths) if config.readonly_paths else "(none)"
        if workspace_readonly:
            return (
                f"mode={config.mode.value}; workspace=readonly; writable=[/tmp]; "
                f"readonly_protected=[{ro_desc}]; network={net_desc}"
            )
        writable = [self._workspace_root.as_posix(), *config.writable_paths]
        writable_desc = ", ".join(dict.fromkeys(writable))
        return (
            f"mode={config.mode.value}; writable=[{writable_desc}]; "
            f"readonly_protected=[{ro_desc}]; network={net_desc}"
        )


def _append_sandbox_note_if_failed(
    result: ToolResult,
    boundary: str,
    *,
    workspace_readonly: bool = False,
) -> ToolResult:
    """沙箱内命令非零退出时补充当前边界与提权提示，交由 LLM 决策是否拆分重试。"""

    try:
        payload = json.loads(result.content)
    except (TypeError, ValueError):
        return result
    if not isinstance(payload, dict) or payload.get("ok") is not False or "error" in payload:
        return result
    if workspace_readonly:
        payload["sandbox_note"] = (
            f"Executed inside read-only subagent sandbox ({boundary}). "
            "The workspace is mounted read-only for subagent shell commands; "
            "use edit_file for file changes or write temporary files under /tmp."
        )
    else:
        payload["sandbox_note"] = (
            f"Executed inside sandbox ({boundary}). "
            "If this failure is caused by sandbox restrictions, retry only the minimal "
            "command needing extra access with sandbox='expanded' "
            "(allow_network / extra_writable_paths) or sandbox='unsandboxed' and a justification."
        )
    return ToolResult(
        content=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        kind=result.kind,
    )


def _resolve_path(raw: str, *, base: Path) -> Path:
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve(strict=False)


def _resolve_readonly_paths(workspace_root: Path, entries: tuple[str, ...]) -> tuple[Path, ...]:
    return tuple(_resolve_path(entry, base=workspace_root) for entry in entries)


def _is_within(target: Path, root: Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        return False


def _is_writable(target: Path, workspace_root: Path, config: SandboxConfig) -> bool:
    roots: list[Path] = [workspace_root]
    for raw in config.writable_paths:
        roots.append(_resolve_path(raw, base=workspace_root))
    return any(_is_within(target, root) for root in roots)


__all__ = [
    "BubblewrapSandbox",
    "build_bwrap_argv",
    "parse_command_sandbox_args",
    "spawn_host_bash",
]
