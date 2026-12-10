"""``run_background`` / ``cancel_background`` 两个固定 Meta Tool。"""

from __future__ import annotations

from collections.abc import Mapping

from agent.core.application.ports.tasks import BackgroundTaskPort
from agent.core.domain.tasks import BackgroundTaskConflict
from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
    ok_result,
)
from agent.core.infrastructure.metatools.shell.bash import (
    SANDBOX_ARGUMENT_PROPERTIES,
)

RUN_BACKGROUND_DEFINITION = ToolMetadata(
    name="run_background",
    description=(
        "Start a long-running bash command in the background (inside Linux bubblewrap "
        "sandbox by default) and return immediately. The task is identified by 'name'. "
        "When it finishes, a completion message with its exit status and output is "
        "delivered back to you as a new incoming message, so do NOT poll or wait for it. "
        "A name cannot be reused while that task is still running."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "pattern": "\\S",
                "description": "The full bash command line to run in the background.",
            },
            "name": {
                "type": "string",
                "pattern": "^[A-Za-z0-9_-]+$",
                "description": "Stable name for this task; reuse it after completion.",
            },
            **SANDBOX_ARGUMENT_PROPERTIES,
        },
        "required": ["command", "name"],
        "additionalProperties": False,
    },
)

CANCEL_BACKGROUND_DEFINITION = ToolMetadata(
    name="cancel_background",
    description=(
        "Cancel a running background task started with run_background. "
        "The task's process group is terminated and its name is released."
    ),
    parameters={
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "pattern": "^[A-Za-z0-9_-]+$",
                "description": "Name of the background task to cancel.",
            },
        },
        "required": ["name"],
        "additionalProperties": False,
    },
)


class RunBackgroundTool(AgentTool):
    """启动后立即返回，完成通知经消息总线回到发起会话。"""

    def __init__(
        self,
        manager: BackgroundTaskPort,
        *,
        definition: ToolMetadata = RUN_BACKGROUND_DEFINITION,
    ) -> None:
        self._manager = manager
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
                (
                    "Refusing to start background task without a process spawner "
                    "from ToolRunner."
                ),
            )
        name = str(arguments["name"]).strip()
        command = str(arguments["command"])
        try:
            await self._manager.create(
                session_id=context.caller_session_id,
                name=name,
                command=command,
                spawner=context.spawner,
            )
        except BackgroundTaskConflict as exc:
            return error_result(
                "background_task_exists",
                str(exc),
                details={"active_names": list(exc.active_names)},
            )
        except Exception as exc:
            return error_result("background_task_start_failed", str(exc))
        return ok_result({"status": "started", "name": name})


class CancelBackgroundTool(AgentTool):
    """取消当前会话内的后台任务。"""

    def __init__(
        self,
        manager: BackgroundTaskPort,
        *,
        definition: ToolMetadata = CANCEL_BACKGROUND_DEFINITION,
    ) -> None:
        self._manager = manager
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
        name = str(arguments["name"]).strip()
        cancelled = await self._manager.cancel(
            session_id=context.caller_session_id,
            name=name,
        )
        if not cancelled:
            active = await self._manager.active_names(context.caller_session_id)
            return error_result(
                "background_task_not_found",
                f"No running background task named '{name}'.",
                details={"active_names": list(active)},
            )
        return ok_result({"status": "cancelled", "name": name})


__all__ = [
    "CANCEL_BACKGROUND_DEFINITION",
    "RUN_BACKGROUND_DEFINITION",
    "CancelBackgroundTool",
    "RunBackgroundTool",
]
