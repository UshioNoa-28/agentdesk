"""子进程有界输出收集与进程组回收的共享辅助。"""

from __future__ import annotations

import asyncio
import os
import signal
from collections import deque

MAX_OUTPUT_BYTES = 65_536
# 每路只保留头部与尾部各一半，溢出的字节继续排空但只计数不存储：
# 内存峰值恒定，且子进程永远不会因 pipe 写满而阻塞。
_OUTPUT_HEAD_BYTES = MAX_OUTPUT_BYTES // 2
_OUTPUT_TAIL_BYTES = MAX_OUTPUT_BYTES - _OUTPUT_HEAD_BYTES
_READ_CHUNK_BYTES = MAX_OUTPUT_BYTES


async def collect_output(
    process: asyncio.subprocess.Process,
) -> tuple[tuple[bytes, bool], tuple[bytes, bool]]:
    """并行有界地排空两条管道，然后回收进程本体。"""

    stdout, stderr = await asyncio.gather(
        _drain_bounded(process.stdout),
        _drain_bounded(process.stderr),
    )
    await process.wait()
    return stdout, stderr


async def _drain_bounded(reader: asyncio.StreamReader | None) -> tuple[bytes, bool]:
    """分块读取一路管道：只保留头部与尾部各固定额度，其余计数后丢弃。"""

    if reader is None:
        return b"", False
    head = bytearray()
    tail: deque[bytes] = deque()
    tail_bytes = 0
    total = 0
    while chunk := await reader.read(_READ_CHUNK_BYTES):
        total += len(chunk)
        if len(head) < _OUTPUT_HEAD_BYTES:
            split = _OUTPUT_HEAD_BYTES - len(head)
            head += chunk[:split]
            chunk = chunk[split:]
        if not chunk:
            continue
        tail.append(chunk)
        tail_bytes += len(chunk)
        while tail_bytes > _OUTPUT_TAIL_BYTES:
            excess = tail_bytes - _OUTPUT_TAIL_BYTES
            oldest = tail[0]
            if len(oldest) <= excess:
                tail.popleft()
                tail_bytes -= len(oldest)
            else:
                tail[0] = oldest[excess:]
                tail_bytes -= excess
    return bytes(head) + b"".join(tail), total > MAX_OUTPUT_BYTES


def terminate_process(process: asyncio.subprocess.Process) -> None:
    """结束进程及其同组子进程。"""

    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.kill()
    except ProcessLookupError:
        pass


async def terminate_and_reap(process: asyncio.subprocess.Process) -> None:
    """终止进程组并回收退出状态。"""

    terminate_process(process)
    try:
        await asyncio.shield(process.wait())
    except (ProcessLookupError, RuntimeError):
        return


__all__ = [
    "MAX_OUTPUT_BYTES",
    "collect_output",
    "terminate_and_reap",
    "terminate_process",
]