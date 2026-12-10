"""按 key 的独占锁服务:checkout/release 语义、跨进程互斥、进程死亡自动回收。"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from agent.core.infrastructure.lock_service import FileLockService
from agent.exceptions import LockBusyError

_CHILD_HOLD = """
import fcntl, sys, time
path = sys.argv[1]
handle = open(path, "a+b")
fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
print("locked", flush=True)
time.sleep(float(sys.argv[2]))
"""


class FileLockServiceTests(TestCase):
    def test_same_key_conflicts_and_releases(self) -> None:
        with TemporaryDirectory() as directory:
            locks = FileLockService(Path(directory) / "locks")

            locks.checkout("sess-1")
            with self.assertRaises(LockBusyError):
                locks.checkout("sess-1")
            # 不同 key 互不影响。
            locks.checkout("sess-2")
            locks.release("sess-1")
            locks.checkout("sess-1")  # 交权后可重取
            locks.release("sess-2")
            locks.release("sess-1")

    def test_a_second_service_instance_shares_the_kernel_lock(self) -> None:
        """句柄由服务自持,但互斥的真凭据是内核 flock:换实例也抢不到。"""

        with TemporaryDirectory() as directory:
            lock_dir = Path(directory) / "locks"
            first = FileLockService(lock_dir)
            second = FileLockService(lock_dir)
            first.checkout("sess-1")
            try:
                with self.assertRaises(LockBusyError):
                    second.checkout("sess-1")
            finally:
                first.release("sess-1")
            second.checkout("sess-1")
            second.release("sess-1")

    def test_release_is_idempotent(self) -> None:
        with TemporaryDirectory() as directory:
            locks = FileLockService(Path(directory) / "locks")
            locks.checkout("sess-a")
            locks.release("sess-a")
            locks.release("sess-a")  # 未持有即无操作
            locks.checkout("sess-a")
            locks.release("sess-a")

    def test_lock_released_when_holding_process_dies(self) -> None:
        """内核负责回收:flock 随持锁进程退出自动消失,无需租约/心跳。"""

        with TemporaryDirectory() as directory:
            lock_dir = Path(directory) / "locks"
            locks = FileLockService(lock_dir)
            lock_path = lock_dir / "sess-1.lock"

            child = subprocess.Popen(
                [sys.executable, "-c", _CHILD_HOLD, str(lock_path), "3"],
                stdout=subprocess.PIPE,
                text=True,
            )
            try:
                assert child.stdout is not None
                self.assertEqual("locked", child.stdout.readline().strip())

                with self.assertRaises(LockBusyError):
                    locks.checkout("sess-1")

                child.kill()
                child.wait(timeout=5)

                started = time.monotonic()
                while True:  # SIGKILL 后内核释放通常瞬时,留 2s 容忍调度
                    try:
                        locks.checkout("sess-1")
                        locks.release("sess-1")
                        break
                    except LockBusyError:
                        if time.monotonic() - started > 2:
                            self.fail("lock not reclaimed after holder died")
                        time.sleep(0.05)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_lock_files_created_lazily_in_configured_dir(self) -> None:
        with TemporaryDirectory() as directory:
            lock_dir = Path(directory) / "deep" / "locks"
            locks = FileLockService(lock_dir)
            locks.checkout("sess-a")
            self.assertTrue((lock_dir / "sess-a.lock").exists())
            locks.release("sess-a")
