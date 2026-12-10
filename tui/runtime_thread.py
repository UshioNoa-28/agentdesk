"""嵌入式运行时的专用线程：事件循环、启动/关闭序列与协程提交。

线程持有一个新的事件循环和 ``AgentBootstrap`` 的启停序列；同步侧经
``run_coroutine_threadsafe`` 把协程交进来。启动配置快照由调用方传入
（P1 的 ``StartupConfig``），本模块不重新读环境。

启动失败在构造时立即抛出，且抛出前已经把残局收干净：取消没跑完的
``start``、按 bootstrap 的逆序释放已建立的连接、关掉循环。半启动的运行时
不允许留下后台活动，否则一次失败的重试尝试会堆积线程。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from agent.bootstrap import AgentBootstrap
from agent.core.infrastructure.settings import StartupConfig
from tui.helpers import silence_background_loggers
from tui.ports import AgentApiError

STARTUP_TIMEOUT_SECONDS = 60.0
SHUTDOWN_TIMEOUT_SECONDS = 30.0

STARTUP_TIMEOUT_MESSAGE = "Embedded Agent runtime failed to start in time"

logger = logging.getLogger("tui.runtime_thread")


class AgentRuntimeThread:
    """专用线程 + 事件循环；启动失败在构造时立即抛出。"""

    def __init__(self, config: StartupConfig) -> None:
        self.bootstrap = AgentBootstrap(config)
        self.loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        # 构造方放弃等待的标志：先置位再通知循环，_run 一侧不会漏掉这一手。
        self._abandoned = False
        # 只有循环已经交到 run_forever 手里，放弃动作才可以直接停它；
        # _abandon_now 与 _run 同线程，读这个标志不存在竞态。
        self._serving = False
        self._boot_task: asyncio.Task[None] | None = None
        self._thread = threading.Thread(target=self._run, name="agent-runtime", daemon=True)
        self._thread.start()
        if not self._ready.wait(STARTUP_TIMEOUT_SECONDS):
            self._abandoned = True
            try:
                self.loop.call_soon_threadsafe(self._abandon_now)
            except RuntimeError:
                pass  # 线程已经自己收摊
            self._join()
            raise AgentApiError(STARTUP_TIMEOUT_MESSAGE)
        if self._startup_error is not None:
            # 线程自知失败，清理完才退出；等它退出再抛，构造方不会看到残留活动。
            self._join()
            raise self._startup_error

    async def _boot(self) -> None:
        try:
            await self.bootstrap.start()
        except asyncio.CancelledError:
            # 构造方超时后取消：按超时失败处理，不把 CancelledError 抛给同步侧。
            self._startup_error = AgentApiError(STARTUP_TIMEOUT_MESSAGE)
        except BaseException as exc:  # noqa: BLE001 - 透传给构造方
            self._startup_error = exc
        finally:
            self._ready.set()

    def _abandon_now(self) -> None:
        """构造方放弃后在 loop 线程里执行的动作（也保证 _run 看得见）。"""

        self._abandoned = True
        task = self._boot_task
        if task is not None and not task.done():
            task.cancel()  # _boot 会把这次取消记成超时失败
            return
        # start 已经跑完（或线程已退出这层）：按失败收尾，否则 run_forever 永不返回。
        if self._startup_error is None:
            self._startup_error = AgentApiError(STARTUP_TIMEOUT_MESSAGE)
        if self._serving:
            self.loop.stop()

    def _run(self) -> None:
        silence_background_loggers()
        asyncio.set_event_loop(self.loop)
        try:
            self._boot_task = self.loop.create_task(self._boot())
            if self._abandoned:
                self._abandon_now()
            try:
                self.loop.run_until_complete(self._boot_task)
            except asyncio.CancelledError:
                # 放弃动作取消了 start：_boot 未必来得及记账，这里补上同一个失败。
                if self._startup_error is None:
                    self._startup_error = AgentApiError(STARTUP_TIMEOUT_MESSAGE)
            if self._startup_error is None:
                self._serving = True
                self.loop.run_forever()
                self._serving = False
                if self._startup_error is None:
                    return  # 正常停机：bootstrap.stop 由 shutdown() 负责
            self.loop.run_until_complete(self._cleanup())
        finally:
            self.loop.close()

    async def _cleanup(self) -> None:
        """启动失败的残局：逆序释放已建立的连接，再取消残留协程。"""

        try:
            await self.bootstrap.stop()
        except Exception:  # noqa: BLE001 - 清理失败不许盖掉启动失败
            logger.exception("Failed to clean up after an aborted Agent runtime start")
        orphans = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in orphans:
            task.cancel()
        if orphans:
            await asyncio.gather(*orphans, return_exceptions=True)

    def _join(self) -> None:
        self._thread.join(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        if self._thread.is_alive():
            raise AgentApiError(
                "Embedded Agent runtime thread did not exit within the shutdown timeout"
            )
        if not self.loop.is_closed():
            # 线程在能关循环之前就退出了（例如 _run 自身抛错），由构造方补上。
            self.loop.close()

    def submit(self, coro: Any, timeout: float | None) -> Any:
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result(timeout)

    def shutdown(self) -> None:
        if not self.loop.is_running():
            return

        async def _bye() -> None:
            await self.bootstrap.stop()

        try:
            asyncio.run_coroutine_threadsafe(_bye(), self.loop).result(SHUTDOWN_TIMEOUT_SECONDS)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self._join()


__all__ = ["AgentRuntimeThread"]
