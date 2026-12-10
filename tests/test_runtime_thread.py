"""嵌入式运行时线程的生命周期：启动失败必须把线程、循环与残局收干净。

判据是"构造方抛出之后"的实际状态：没有 ``agent-runtime`` 线程存活、
循环已关闭、``bootstrap.stop`` 被调用过（部分初始化的连接得到释放）。
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from pathlib import Path
from unittest import TestCase, mock

import tui.runtime_thread as runtime_thread
from agent.core.infrastructure.settings import StartupConfig
from tui.local_client import LocalApiClient
from tui.ports import AgentApiError


def _agent_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "agent-runtime" and t.is_alive()}


_instances: list["_RecordingBootstrap"] = []


class _RecordingBootstrap:
    """记录 start/stop 调用与启动所在线程的循环，用来观察失败路径的清理。"""

    def __init__(self, config: StartupConfig) -> None:
        self.config = config
        self.start_calls = 0
        self.stop_calls = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        _instances.append(self)

    async def start(self) -> None:
        self.start_calls += 1
        self.loop = asyncio.get_running_loop()
        raise RuntimeError("provider exploded during start")

    async def stop(self) -> None:
        self.stop_calls += 1


class _HangingBootstrap(_RecordingBootstrap):
    """start 永不返回：演练构造方的等待上限。"""

    async def start(self) -> None:
        self.start_calls += 1
        self.loop = asyncio.get_running_loop()
        await asyncio.sleep(3600)


class _WorkingBootstrap(_RecordingBootstrap):
    async def start(self) -> None:
        self.start_calls += 1
        self.loop = asyncio.get_running_loop()


class _ThreadBaselineMixin:
    """只断言本测试新建的运行时线程被回收。

    套件里 ``tests/test_cli_smoke.py`` 有若干测试构造了带真实
    ``LocalApiClient`` 的 App 却不 close,其运行时线程会常驻整个会话;
    那是既有测试的清理问题,不该由本文件的断言顺带掩盖或放大。
    """

    def setUp(self) -> None:
        super().setUp()  # type: ignore[misc]
        self._baseline_threads = _agent_threads()

    def assert_runtime_threads_reclaimed(self) -> None:
        self.assertEqual(set(), _agent_threads() - self._baseline_threads)


class StartupFailureTests(_ThreadBaselineMixin, TestCase):
    def setUp(self) -> None:
        super().setUp()
        _instances.clear()
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)
        env = mock.patch.dict(
            os.environ,
            {
                "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'runtime.db'}",
                "SESSION_LOCK_DIR": str(root / "locks"),
                "WORKSPACE_ROOT": str(root),
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.config = StartupConfig.load()

    def _spy_new_loops(self) -> list[asyncio.AbstractEventLoop]:
        """记下本测试期间创建的循环，便于断言它真的被关闭了。"""

        created: list[asyncio.AbstractEventLoop] = []
        real_new_event_loop = asyncio.new_event_loop

        def _spy() -> asyncio.AbstractEventLoop:
            loop = real_new_event_loop()
            created.append(loop)
            return loop

        patch = mock.patch.object(asyncio, "new_event_loop", _spy)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(lambda: [loop.close() for loop in created if not loop.is_closed()])
        return created

    def test_a_failed_start_is_reclaimed_before_the_constructor_raises(self) -> None:
        with mock.patch.object(runtime_thread, "AgentBootstrap", _RecordingBootstrap):
            with self.assertRaises(RuntimeError):
                runtime_thread.AgentRuntimeThread(self.config)

        bootstrap = _instances[0]
        self.assertEqual(1, bootstrap.stop_calls)
        self.assertIsNotNone(bootstrap.loop)
        self.assertTrue(bootstrap.loop.is_closed())
        self.assert_runtime_threads_reclaimed()

    def test_a_hung_start_is_cancelled_cleaned_and_reported(self) -> None:
        with (
            mock.patch.object(runtime_thread, "AgentBootstrap", _HangingBootstrap),
            mock.patch.object(runtime_thread, "STARTUP_TIMEOUT_SECONDS", 0.05),
        ):
            with self.assertRaises(AgentApiError):
                runtime_thread.AgentRuntimeThread(self.config)

        bootstrap = _instances[0]
        self.assertEqual(1, bootstrap.start_calls)
        self.assertEqual(1, bootstrap.stop_calls)
        self.assertTrue(bootstrap.loop.is_closed())
        self.assert_runtime_threads_reclaimed()

    def test_a_thread_that_dies_before_the_loop_runs_leaves_no_open_loop(self) -> None:
        created = self._spy_new_loops()
        # 线程在循环跑起来之前就异常退出：接住 excepthook 既避免警告，
        # 也证明失败确实来自注入的那一手，而不是超时判断自己出错。
        died: list[BaseException | None] = []

        def _hook(hook_args: threading.ExceptHookArgs) -> None:
            died.append(hook_args.exc_value)

        with (
            mock.patch.object(threading, "excepthook", _hook),
            mock.patch.object(runtime_thread, "STARTUP_TIMEOUT_SECONDS", 0.05),
            mock.patch.object(
                runtime_thread,
                "silence_background_loggers",
                side_effect=RuntimeError("ui boom"),
            ),
        ):
            with self.assertRaises(AgentApiError):
                runtime_thread.AgentRuntimeThread(self.config)

        self.assertEqual(1, len(died))
        self.assertIsInstance(died[0], RuntimeError)
        self.assert_runtime_threads_reclaimed()
        self.assertEqual(1, len(created))
        self.assertTrue(created[0].is_closed())

    def test_abandoning_a_serving_runtime_cleans_up_before_the_thread_exits(self) -> None:
        """超时判定与 start 完成抢同一时刻时的落点：放弃动作正在服务中执行。

        start 已经成功、循环已经在 serve，构造方却已经放弃等待——这一手必须
        同样走失败收尾，否则线程会停在 run_forever 里永不交权。
        """

        with mock.patch.object(runtime_thread, "AgentBootstrap", _WorkingBootstrap):
            runtime = runtime_thread.AgentRuntimeThread(self.config)
        self.assertTrue(runtime.loop.is_running())

        runtime.loop.call_soon_threadsafe(runtime._abandon_now)
        runtime._thread.join(timeout=5.0)

        self.assertFalse(runtime._thread.is_alive())
        self.assertTrue(runtime.loop.is_closed())
        self.assertEqual(1, _instances[0].stop_calls)
        self.assert_runtime_threads_reclaimed()

    def test_a_second_attempt_can_start_after_a_failed_one(self) -> None:
        with mock.patch.object(runtime_thread, "AgentBootstrap", _RecordingBootstrap):
            with self.assertRaises(RuntimeError):
                runtime_thread.AgentRuntimeThread(self.config)
        with mock.patch.object(runtime_thread, "AgentBootstrap", _WorkingBootstrap):
            runtime = runtime_thread.AgentRuntimeThread(self.config)
        try:
            self.assertEqual(1, _instances[1].start_calls)
            self.assertTrue(runtime.loop.is_running())
        finally:
            runtime.shutdown()

        self.assert_runtime_threads_reclaimed()
        self.assertTrue(_instances[1].loop.is_closed())


class ClientRuntimeOwnershipTests(_ThreadBaselineMixin, TestCase):
    """运行时仍由客户端按首次调用惰性持有：失败尝试不许被缓存。"""

    def setUp(self) -> None:
        super().setUp()
        _instances.clear()
        self._directory = tempfile.TemporaryDirectory()
        root = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)
        env = mock.patch.dict(
            os.environ,
            {
                "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'client.db'}",
                "SESSION_LOCK_DIR": str(root / "locks"),
                "WORKSPACE_ROOT": str(root),
            },
        )
        env.start()
        self.addCleanup(env.stop)

    def test_a_client_closed_before_any_call_never_starts_the_runtime(self) -> None:
        client = LocalApiClient()
        client.close()

        self.assertIsNone(client._runtime)
        self.assertEqual([], _instances)
        self.assert_runtime_threads_reclaimed()

    def test_a_failed_first_call_leaves_no_cached_runtime(self) -> None:
        client = LocalApiClient()
        try:
            with mock.patch.object(runtime_thread, "AgentBootstrap", _RecordingBootstrap):
                with self.assertRaises(AgentApiError) as caught:
                    client.health()
            self.assertEqual(500, caught.exception.status_code)
            self.assertIsNone(client._runtime)
            self.assert_runtime_threads_reclaimed()

            with mock.patch.object(runtime_thread, "AgentBootstrap", _WorkingBootstrap):
                self.assertEqual({"status": "ok"}, client.health())
            self.assertIsNotNone(client._runtime)
        finally:
            client.close()

        self.assert_runtime_threads_reclaimed()
        self.assertTrue(_instances[-1].loop.is_closed())
