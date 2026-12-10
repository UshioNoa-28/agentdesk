"""独立 JSON-RPC 2.0 over stdio 客户端（零 ``agent.*`` 依赖）。

负责以独立子进程方式拉起 Agent 运行时（默认 ``python -m agent --rpc``，也可替换为
任意兼容 JSON-RPC 2.0 NDJSON 协议的命令或容器代理），通过 stdin/stdout 双向通信，
并把子进程 stderr 独立落盘到诊断日志。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_STREAM_LIMIT_BYTES = 16 * 1024 * 1024


class RpcCallError(RuntimeError):
    """远端 Agent RPC 返回 JSON-RPC error 或连接意外中断时抛出。"""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


EventCallback = Callable[[dict[str, Any]], None]


class StdioRpcClient:
    """面向独立 Agent 子进程的异步 JSON-RPC 2.0 客户端。"""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        cwd: Path,
        env: Mapping[str, str],
        stderr_log_path: Path | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self._command = (
            tuple(command)
            if command is not None
            else (sys.executable, "-u", "-m", "agent", "--rpc")
        )
        self._cwd = cwd
        self._env = dict(env)
        self._stderr_log_path = stderr_log_path
        self._on_event = on_event

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_fp: Any = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._closed = False

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode if self._proc is not None else None

    async def start(self) -> None:
        """启动子进程并开启后台 stdout/stderr 读取协程。"""

        if self._stderr_log_path is not None:
            self._stderr_log_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_fp = self._stderr_log_path.open("w", encoding="utf-8")

        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            cwd=str(self._cwd),
            env=self._env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_LIMIT_BYTES,
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = 60.0,
    ) -> Any:
        """发送一条 JSON-RPC 请求并等待匹配 id 的响应。"""

        if self._proc is None or self._proc.stdin is None:
            raise RpcCallError("RPC client is not started")
        if self._proc.returncode is not None:
            raise RpcCallError(
                f"Agent RPC subprocess already exited with code {self._proc.returncode}"
            )

        self._next_id += 1
        req_id = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut

        frame = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": dict(params or {}),
        }
        raw = (json.dumps(frame, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        try:
            async with self._write_lock:
                self._proc.stdin.write(raw)
                await self._proc.stdin.drain()
            if timeout is not None:
                return await asyncio.wait_for(fut, timeout=timeout)
            return await fut
        except Exception:
            self._pending.pop(req_id, None)
            raise

    def send_notification_nowait(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        """以 fire-and-forget 方式异步发一条无需等待结果的 RPC 调用（用于事件回调回复中断）。"""

        asyncio.create_task(self._fire_and_forget(method, params))

    async def _fire_and_forget(
        self,
        method: str,
        params: Mapping[str, Any] | None,
    ) -> None:
        with contextlib.suppress(Exception):
            await self.call(method, params, timeout=15.0)

    async def close(self, *, shutdown_timeout: float = 10.0) -> None:
        """优雅发送 ``shutdown``、关闭管道并兜底清理子进程，杜绝僵尸进程。"""

        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            if proc.returncode is None:
                with contextlib.suppress(Exception):
                    await self.call("shutdown", timeout=min(5.0, shutdown_timeout))
            if proc.stdin is not None and not proc.stdin.is_closing():
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=shutdown_timeout)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=3.0)
                    except TimeoutError:
                        with contextlib.suppress(ProcessLookupError):
                            proc.kill()
                        await proc.wait()

        for task in (self._reader_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

        self._fail_all_pending(RpcCallError("RPC client closed"))
        if self._stderr_fp is not None:
            with contextlib.suppress(Exception):
                self._stderr_fp.close()
            self._stderr_fp = None

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    self._handle_response(msg)
                elif msg.get("method") == "event" and isinstance(msg.get("params"), dict):
                    if self._on_event is not None:
                        with contextlib.suppress(Exception):
                            self._on_event(msg["params"])
        finally:
            rc = self._proc.returncode
            if rc is None:
                with contextlib.suppress(TimeoutError):
                    rc = await asyncio.wait_for(self._proc.wait(), timeout=1.0)
            self._fail_all_pending(
                RpcCallError(f"Agent RPC subprocess closed unexpectedly (exit={rc})")
            )

    async def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while True:
            chunk = await self._proc.stderr.read(4096)
            if not chunk:
                break
            if self._stderr_fp is not None:
                self._stderr_fp.write(chunk.decode("utf-8", errors="replace"))
                self._stderr_fp.flush()

    def _handle_response(self, msg: dict[str, Any]) -> None:
        req_id = msg.get("id")
        if not isinstance(req_id, int):
            return
        fut = self._pending.pop(req_id, None)
        if fut is None or fut.done():
            return
        if "error" in msg and isinstance(msg["error"], dict):
            err = msg["error"]
            fut.set_exception(
                RpcCallError(
                    str(err.get("message") or "RPC error"),
                    code=err.get("code") if isinstance(err.get("code"), int) else None,
                )
            )
        else:
            fut.set_result(msg.get("result"))

    def _fail_all_pending(self, exc: Exception) -> None:
        for req_id in list(self._pending):
            fut = self._pending.pop(req_id, None)
            if fut is not None and not fut.done():
                fut.set_exception(exc)


__all__ = ["EventCallback", "RpcCallError", "StdioRpcClient"]
