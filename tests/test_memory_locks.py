"""P2 记忆整理资源锁的并发验收（计划 6.5 矩阵）。

锁身份派生自被保护的记忆根：同 home 不同 workspace 必须争用同一把
user 层锁；跨进程场景用子进程 + 显式同步信号验证，不靠固定 sleep。
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from agent.core.domain.model_messages import ModelTurn
from agent.exceptions import LockBusyError
from agent.modules.memory.domain.models import MemoryLayer, MemoryOperation
from agent.modules.memory.infrastructure import MemoryConsolidationLock, MemoryStore
from tests.test_memory_consolidator import (
    _SESSION,
    _final_turn,
    _fixture,
    _inbox_lines,
    _ScriptedModel,
    _store,
)


def _lock_for(store: MemoryStore) -> MemoryConsolidationLock:
    return MemoryConsolidationLock([store.layer_root(layer) for layer in MemoryLayer])


def _remember(store, content: str) -> None:
    store.record(MemoryOperation.REMEMBER, content, session_id=_SESSION, layer=MemoryLayer.PROJECT)


def _roots_for(start: Path, home: Path) -> list[Path]:
    """与 tests.test_memory_consolidator._store 相同的根布局：start 下还有一层 workspace。"""

    return [
        start / "workspace" / ".agent-desk" / ".memory",
        home / ".agent-desk" / ".memory",
    ]


class LockScopeTests(IsolatedAsyncioTestCase):
    """矩阵 1~5：锁根派生、去重、回滚与独立性。"""

    def test_same_home_different_workspace_contends_user_lock(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            holder = _lock_for(_store(root / "a", home=home))
            holder.checkout()
            try:
                with self.assertRaises(LockBusyError):
                    _lock_for(_store(root / "b", home=home)).checkout()
            finally:
                holder.release()
            challenger = _lock_for(_store(root / "b", home=home))
            challenger.checkout()  # 释放后另一整理者能立即取得
            challenger.release()

    def test_different_home_same_project_root_contends_project_lock(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "workspace"
            holder = _lock_for(_store(workspace, home=root / "home-a"))
            holder.checkout()
            try:
                with self.assertRaises(LockBusyError):
                    _lock_for(_store(workspace, home=root / "home-b")).checkout()
            finally:
                holder.release()

    def test_disjoint_homes_and_projects_lock_independently(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lock_a = _lock_for(_store(root / "wa", home=root / "ha"))
            lock_b = _lock_for(_store(root / "wb", home=root / "hb"))
            lock_a.checkout()
            lock_b.checkout()  # 两轮可独立取得
            lock_a.release()
            lock_b.release()

    def test_same_user_and_project_root_locks_once(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = _store(root / "same", home=root / "same")
            lock = _lock_for(store)
            lock.checkout()  # 根相同只锁一次，不假冲突
            lock.release()
            challenger = _lock_for(store)
            challenger.checkout()
            challenger.release()

    def test_partial_conflict_rolls_back_acquired_locks(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store_b = _store(root / "wb", home=root / "shared-home")
            ordered = sorted(store_b.layer_root(layer) for layer in MemoryLayer)
            blocker = MemoryConsolidationLock([ordered[-1]])  # 冲突落在排序后的第二把
            blocker.checkout()
            try:
                with self.assertRaises(LockBusyError):
                    _lock_for(store_b).checkout()
                # 第一把已回滚：另一个整理者能立即单独取得它。
                bystander = MemoryConsolidationLock([ordered[0]])
                bystander.checkout()
                bystander.release()
            finally:
                blocker.release()

    def test_lock_files_live_under_layer_roots(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = _store(root)
            lock = _lock_for(store)
            lock.checkout()
            try:
                for layer in MemoryLayer:
                    lock_file = store.layer_root(layer) / ".locks" / "consolidation.lock"
                    self.assertTrue(lock_file.is_file(), lock_file)
            finally:
                lock.release()


class LockLifecycleTests(IsolatedAsyncioTestCase):
    """矩阵 6~7、9：异常、取消与关闭时的释放/零副作用。"""

    async def test_cancelled_round_releases_locks_and_keeps_records(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = _store(root)
            _remember(store, "fact")

            class _Hang:
                async def ainvoke(self, **_kwargs: object) -> ModelTurn:
                    await asyncio.sleep(30)
                    raise AssertionError("unreachable")

            consolidator = _fixture(root, _Hang(), lock=_lock_for(store))
            task = asyncio.create_task(consolidator.consolidate(session_id=_SESSION))
            await asyncio.sleep(0.05)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            challenger = _lock_for(_store(root))
            challenger.checkout()  # 取消后锁已全部释放
            challenger.release()
            self.assertEqual(1, len(_inbox_lines(root)))

    async def test_model_failure_releases_lock_and_keeps_records(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = _store(root)
            _remember(store, "fact")

            class _Boom:
                async def ainvoke(self, **_kwargs: object) -> ModelTurn:
                    raise RuntimeError("provider exploded")

            with self.assertLogs("agent.modules.memory.application.consolidator", level="ERROR"):
                await _fixture(root, _Boom(), lock=_lock_for(store)).consolidate(
                    session_id=_SESSION
                )
            challenger = _lock_for(_store(root))
            challenger.checkout()
            challenger.release()
            self.assertEqual(1, len(_inbox_lines(root)))

    async def test_disabled_memory_never_checks_out_or_creates_dirs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = _store(root, enabled=False)
            model = _ScriptedModel([_final_turn("done")])
            await _fixture(root, model, enabled=False, lock=_lock_for(store)).consolidate(
                session_id=_SESSION
            )
            self.assertEqual(model.purposes, [])
            for layer in MemoryLayer:
                self.assertFalse((store.layer_root(layer) / ".locks").exists())


class CrossProcessLockTests(IsolatedAsyncioTestCase):
    """矩阵 1 的跨进程证明 + 持锁进程退出后的可取得性。"""

    def _start_holder(self, start: Path, home: Path) -> subprocess.Popen[str]:
        root_strings = [str(root) for root in _roots_for(start, home)]
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "from agent.modules.memory.infrastructure import MemoryConsolidationLock\n"
            f"roots = {root_strings!r}\n"
            "lock = MemoryConsolidationLock(Path(root) for root in roots)\n"
            "lock.checkout()\n"
            "print('HOLDING', flush=True)\n"
            "sys.stdin.readline()\n"
            "lock.release()\n"
            "print('RELEASED', flush=True)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])},
        )
        assert process.stdout is not None
        line = process.stdout.readline()
        if line.strip() != "HOLDING":
            process.kill()
            process.wait(timeout=5)
            raise AssertionError(f"holder child did not signal holding: {line!r}")
        return process

    def _stop_holder(self, process: subprocess.Popen[str]) -> None:
        if process.poll() is None:
            assert process.stdin is not None
            process.stdin.write("go\n")
            process.stdin.flush()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def test_child_process_holding_lock_blocks_parent_process(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            process = self._start_holder(root, home)
            try:
                lock = MemoryConsolidationLock(_roots_for(root, home))
                with self.assertRaises(LockBusyError):
                    lock.checkout()
            finally:
                self._stop_holder(process)
            lock.checkout()  # 正常退出（内核释放）后即可取得
            lock.release()

    def test_killed_holder_releases_lock_via_kernel(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            home = root / "home"
            process = self._start_holder(root, home)
            process.kill()
            process.wait(timeout=10)
            lock = MemoryConsolidationLock(_roots_for(root, home))
            deadline = time.monotonic() + 10
            while True:
                try:
                    lock.checkout()
                    break
                except LockBusyError:
                    if time.monotonic() > deadline:
                        self.fail("killed holder still blocks the lock after 10s")
                    time.sleep(0.05)
            lock.release()
