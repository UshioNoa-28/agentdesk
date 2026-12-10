"""后台任务管理器：按会话+名字托管子进程，并在完成时经消息总线回调发起方。"""

from __future__ import annotations

import asyncio
import logging

from agent.core.application.ports.runtime.bus import AgentMessageBusPort
from agent.core.application.ports.tasks import BackgroundTaskPort
from agent.core.domain.multi_agent import AgentMessage
from agent.core.domain.tasks import BackgroundTaskConflict
from agent.core.domain.tools import ProcessSpawner
from agent.core.infrastructure.metatools.shell._process import (
    collect_output,
    terminate_and_reap,
)

logger = logging.getLogger(__name__)

_TASK_SENDER = "background_task"


class BackgroundTaskManager(BackgroundTaskPort):
    """``(session_id, name)`` 唯一标识的后台 bash 任务；完成即释放名字并回报发起会话。"""

    def __init__(self, *, bus: AgentMessageBusPort) -> None:
        self._bus = bus
        self._tasks: dict[tuple[str, str], asyncio.Task[None]] = {}

    def _active_names(self, session_id: str) -> tuple[str, ...]:
        return tuple(name for (sid, name) in self._tasks if sid == session_id)

    async def create(
        self,
        *,
        session_id: str,
        name: str,
        command: str,
        spawner: ProcessSpawner,
    ) -> None:
        session_id = session_id.strip()
        name = name.strip()
        if not session_id or not name:
            raise ValueError("session_id and name are required.")
        target = (session_id, name)
        if target in self._tasks:
            raise BackgroundTaskConflict(
                session_id, name, self._active_names(session_id)
            )
        process = await spawner(command)
        task = asyncio.create_task(self._run(target, command, process))
        self._tasks[target] = task
        task.add_done_callback(lambda _: self._forget(target, task))
        await asyncio.sleep(0)

    def _forget(self, target: tuple[str, str], task: asyncio.Task[None]) -> None:
        if self._tasks.get(target) is task:
            self._tasks.pop(target, None)

    async def cancel(self, *, session_id: str, name: str) -> bool:
        task = self._tasks.pop((session_id.strip(), name.strip()), None)
        if task is None:
            return False
        task.cancel()
        return True

    async def active_names(self, session_id: str) -> tuple[str, ...]:
        return self._active_names(session_id.strip())

    async def stop(self) -> None:
        """终止全部在途任务并等待其收尾（不发回调通知）。"""

        tasks = tuple(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(
        self,
        target: tuple[str, str],
        command: str,
        process: asyncio.subprocess.Process,
    ) -> None:
        session_id, name = target
        try:
            stdout, stderr = await collect_output(process)
            status = f"exit={process.returncode}"
        except asyncio.CancelledError:
            await terminate_and_reap(process)
            return
        finally:
            current = asyncio.current_task()
            if current is not None:
                self._forget(target, current)

        content = _format_result(name, command, status, stdout, stderr)
        try:
            await self._bus.dispatch(
                AgentMessage(
                    content=content,
                    sender=_TASK_SENDER,
                    session_id=session_id,
                )
            )
        except Exception:
            logger.exception("Failed to deliver background task result: %s", name)


def _format_result(
    name: str,
    command: str,
    status: str,
    stdout: tuple[bytes, bool],
    stderr: tuple[bytes, bool],
) -> str:
    out_text = stdout[0].decode(errors="replace").strip()
    err_text = stderr[0].decode(errors="replace").strip()
    lines = [f"[background task '{name}' finished: {status}]", f"command: {command}"]
    if out_text:
        lines.append(f"stdout:\n{out_text}")
        if stdout[1]:
            lines.append("(stdout truncated)")
    if err_text:
        lines.append(f"stderr:\n{err_text}")
        if stderr[1]:
            lines.append("(stderr truncated)")
    if not out_text and not err_text:
        lines.append("(no output)")
    return "\n".join(lines)


__all__ = ["BackgroundTaskManager"]
