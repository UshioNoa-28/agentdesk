"""后台任务管理器与 run_background / cancel_background 工具测试。"""

from __future__ import annotations

import asyncio
import json
from unittest import IsolatedAsyncioTestCase

from agent.core.domain.entities import Session
from agent.core.domain.tasks import BackgroundTaskConflict
from agent.core.domain.tools import ToolContext
from agent.core.infrastructure.metatools.shell import (
    BackgroundTaskManager,
    CancelBackgroundTool,
    RunBackgroundTool,
)
from agent.modules.sandbox import spawn_host_bash

_SPAWN = spawn_host_bash


class _Bus:
    def __init__(self) -> None:
        self.messages = []

    async def dispatch(self, message) -> None:
        self.messages.append(message)


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    async def _poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(_poll(), timeout=timeout)


class BackgroundTaskManagerTests(IsolatedAsyncioTestCase):
    async def test_completion_is_delivered_to_caller_session(self) -> None:
        session = Session.create(title="main")
        bus = _Bus()
        manager = BackgroundTaskManager(bus=bus)

        await manager.create(
            session_id=session.id, name="echo", command="echo hello", spawner=_SPAWN
        )
        await _wait_for(lambda: bool(bus.messages))

        message = bus.messages[0]
        self.assertEqual("background_task", message.sender)
        self.assertEqual("main_agent", message.recipient)
        self.assertEqual(session.id, message.session_id)
        self.assertIn("'echo' finished: exit=0", message.content)
        self.assertIn("hello", message.content)
        self.assertEqual((), await manager.active_names(session.id))

    async def test_subagent_task_notifies_subagent_session_itself(self) -> None:
        main = Session.create(title="main")
        sub = Session.create(title="main_subagent_coder", main_session_id=main.id)
        bus = _Bus()
        manager = BackgroundTaskManager(bus=bus)

        await manager.create(session_id=sub.id, name="echo", command="echo hi", spawner=_SPAWN)
        await _wait_for(lambda: bool(bus.messages))

        self.assertEqual(sub.id, bus.messages[0].session_id)

    async def test_duplicate_name_is_rejected_until_completion(self) -> None:
        session = Session.create(title="main")
        manager = BackgroundTaskManager(bus=_Bus())

        await manager.create(
            session_id=session.id, name="sleepy", command="sleep 5", spawner=_SPAWN
        )
        with self.assertRaises(BackgroundTaskConflict) as raised:
            await manager.create(
                session_id=session.id, name="sleepy", command="true", spawner=_SPAWN
            )
        self.assertEqual(("sleepy",), raised.exception.active_names)

        await manager.stop()
        self.assertEqual((), await manager.active_names(session.id))

    async def test_cancel_releases_name_immediately_and_does_not_notify(self) -> None:
        session = Session.create(title="main")
        bus = _Bus()
        manager = BackgroundTaskManager(bus=bus)

        await manager.create(
            session_id=session.id, name="sleepy", command="sleep 30", spawner=_SPAWN
        )
        self.assertTrue(await manager.cancel(session_id=session.id, name="sleepy"))
        self.assertEqual((), await manager.active_names(session.id))
        self.assertFalse(await manager.cancel(session_id=session.id, name="sleepy"))

        # 取消后同名可立刻复用，且原取消任务不会补发通知。
        await manager.create(
            session_id=session.id, name="sleepy", command="echo reused", spawner=_SPAWN
        )
        await _wait_for(lambda: bool(bus.messages))
        await asyncio.sleep(0.05)

        self.assertEqual(1, len(bus.messages))
        self.assertIn("reused", bus.messages[0].content)

    async def test_cancel_is_scoped_to_creator_session(self) -> None:
        main = Session.create(title="main")
        sub = Session.create(title="main_subagent_coder", main_session_id=main.id)
        manager = BackgroundTaskManager(bus=_Bus())

        await manager.create(session_id=sub.id, name="job", command="sleep 30", spawner=_SPAWN)
        self.assertFalse(await manager.cancel(session_id=main.id, name="job"))
        self.assertTrue(await manager.cancel(session_id=sub.id, name="job"))
        await manager.stop()

    async def test_stop_does_not_dispatch_notifications(self) -> None:
        session = Session.create(title="main")
        bus = _Bus()
        manager = BackgroundTaskManager(bus=bus)

        await manager.create(
            session_id=session.id, name="sleepy", command="sleep 30", spawner=_SPAWN
        )
        await manager.stop()
        await asyncio.sleep(0.05)

        self.assertEqual([], bus.messages)
        self.assertEqual((), await manager.active_names(session.id))


class BackgroundToolsTests(IsolatedAsyncioTestCase):
    async def test_run_tool_missing_env_fails_closed(self) -> None:
        session = Session.create(title="main")
        manager = BackgroundTaskManager(bus=_Bus())
        tool = RunBackgroundTool(manager)

        result = await tool.aexecute(
            {"name": "job", "command": "true"},
            context=ToolContext(caller_session_id=session.id),
        )
        payload = json.loads(result.content)
        self.assertFalse(payload["ok"])
        self.assertEqual("execution_env_missing", payload["error"]["code"])

    async def test_run_tool_reports_duplicate_names_as_tool_error(self) -> None:
        session = Session.create(title="main")
        manager = BackgroundTaskManager(bus=_Bus())
        tool = RunBackgroundTool(manager)
        context = ToolContext(caller_session_id=session.id, spawner=spawn_host_bash)

        first = await tool.aexecute(
            {"name": "dup", "command": "sleep 5"}, context=context
        )
        second = await tool.aexecute(
            {"name": "dup", "command": "true"}, context=context
        )

        self.assertTrue(json.loads(first.content)["ok"])
        payload = json.loads(second.content)
        self.assertFalse(payload["ok"])
        self.assertEqual("background_task_exists", payload["error"]["code"])
        self.assertEqual(["dup"], payload["error"]["details"]["active_names"])
        await manager.stop()

    async def test_cancel_tool_missing_name_reports_active_names(self) -> None:
        session = Session.create(title="main")
        manager = BackgroundTaskManager(bus=_Bus())
        tool = CancelBackgroundTool(manager)

        result = await tool.aexecute(
            {"name": "ghost"}, context=ToolContext(caller_session_id=session.id)
        )

        payload = json.loads(result.content)
        self.assertEqual("background_task_not_found", payload["error"]["code"])
        self.assertEqual([], payload["error"]["details"]["active_names"])


__all__ = ["BackgroundTaskManagerTests", "BackgroundToolsTests"]
