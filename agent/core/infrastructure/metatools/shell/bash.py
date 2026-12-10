"""固定 ``bash`` Meta Tool：通过 ``context.spawner`` 执行命令，对沙箱零依赖。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
    ok_result,
)
from agent.core.infrastructure.metatools.shell._process import (
    collect_output,
    terminate_and_reap,
)

_DEFAULT_TIMEOUT_SECONDS = 60.0
_MAX_TIMEOUT_SECONDS = 600.0

SANDBOX_ARGUMENT_PROPERTIES: dict[str, object] = {
    "sandbox": {
        "type": "string",
        "enum": ["default", "expanded", "unsandboxed"],
        "description": (
            "Sandbox mode (default 'default'). Use 'default' first (no approval prompt, "
            "runs inside bubblewrap). If a command fails due to sandbox restrictions, "
            "retry ONLY the step needing extra access with 'expanded' (stays inside "
            "bubblewrap with allow_network/extra_writable_paths) or 'unsandboxed' "
            "(last resort, one-time host execution), always supplying justification."
        ),
    },
    "allow_network": {
        "type": "boolean",
        "description": "Only with sandbox='expanded': enable network inside bubblewrap.",
    },
    "extra_writable_paths": {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "description": (
            "Only with sandbox='expanded': additional absolute directories/files to bind "
            "writable inside bubblewrap."
        ),
    },
    "justification": {
        "type": "string",
        "description": (
            "Required when sandbox is 'expanded' or 'unsandboxed': concise user-facing "
            "reason explaining why extra permissions are needed."
        ),
    },
}


BASH_DEFINITION = ToolMetadata(
    name="bash",
    description=(
        "Execute a bash command line locally (inside Linux bubblewrap sandbox by default: "
        "workspace writable, host read-only, network disabled). Returns stdout, stderr and "
        "exit_code. Always try sandbox='default' first. If blocked by sandbox restrictions, "
        "retry only the minimal command requiring extra access with sandbox='expanded' "
        "(allow_network/extra_writable_paths) or sandbox='unsandboxed' plus a clear "
        "justification. Each output stream is capped at 64 KiB."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "pattern": "\\S",
                "description": "The full bash command line to execute.",
            },
            "timeout_seconds": {
                "type": "number",
                "minimum": 0.1,
                "maximum": _MAX_TIMEOUT_SECONDS,
                "description": (
                    f"Maximum execution time in seconds; defaults to {_DEFAULT_TIMEOUT_SECONDS:g}."
                ),
            },
            **SANDBOX_ARGUMENT_PROPERTIES,
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


class BashTool(AgentTool):
    """经 ``context.spawner`` 执行命令行；未注入启动器时严格 fail-closed 报错。"""

    def __init__(self, *, definition: ToolMetadata = BASH_DEFINITION) -> None:
        self._definition = definition

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolResult:
        if context.spawner is None:
            return error_result(
                "execution_env_missing",
                "Refusing to execute bash without a process spawner from ToolRunner.",
            )
        command = str(arguments["command"])
        timeout = min(
            float(arguments.get("timeout_seconds", _DEFAULT_TIMEOUT_SECONDS)),
            _MAX_TIMEOUT_SECONDS,
        )
        try:
            process = await context.spawner(command)
        except Exception as exc:
            return error_result("bash_spawn_failed", str(exc))

        timed_out = False
        collection_completed = False
        stdout: tuple[bytes, bool] = (b"", False)
        stderr: tuple[bytes, bool] = (b"", False)
        try:
            stdout, stderr = await asyncio.wait_for(collect_output(process), timeout=timeout)
            collection_completed = True
        except TimeoutError:
            timed_out = True
        finally:
            if not collection_completed:
                await terminate_and_reap(process)

        if timed_out:
            return error_result(
                "bash_timeout",
                f"Command timed out after {timeout:g}s and the process group was killed",
            )

        return ok_result(
            {
                "exit_code": process.returncode,
                "stdout": stdout[0].decode(errors="replace"),
                "stderr": stderr[0].decode(errors="replace"),
                "stdout_truncated": stdout[1],
                "stderr_truncated": stderr[1],
            },
            ok=process.returncode == 0,
        )


__all__ = [
    "BASH_DEFINITION",
    "SANDBOX_ARGUMENT_PROPERTIES",
    "BashTool",
]
