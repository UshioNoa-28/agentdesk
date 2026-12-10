"""AgentDesk 对外 stdio JSON-RPC 2.0（NDJSON）服务端。

将传输无关的 ``AgentBootstrap`` 暴露为标准跨进程协议（每行一条 JSON-RPC 2.0 消息）：
- ``stdout`` 严格独占用于 JSON-RPC 帧输出（启动前把 ``sys.stdout`` 重定向到 ``sys.stderr``，
  避免任意第三方日志或 ``print`` 污染协议流）；
- 每条入站请求在独立协程中并发派发，因此耗时较长的 ``agent/ask`` 不会阻塞同一连接上的
  ``agent/resume``、``suspension/list``、``agent/cancel`` 或 ``session/metrics``；
- ``StreamHub`` 会话事件以标准 JSON-RPC Notification（``method="event"``）实时推送；
- ``stdin`` 遇到 EOF 或收到 ``shutdown`` 时优雅取消在途任务并执行 ``AgentBootstrap.stop()``。
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.metadata
import json
import logging
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TextIO

from agent.bootstrap import AgentBootstrap
from agent.core.application.hooks import HookBus
from agent.core.application.ports.runtime import AgentStreamHubPort
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.hooks import (
    AfterModelHookContext,
    AfterToolHookContext,
    BeforeModelHookContext,
    BeforeToolHookContext,
)
from agent.core.domain.interruption import (
    AskUserRequest,
    PermissionRequest,
    SuspendedItem,
    Suspension,
)
from agent.core.domain.messages import MessageKind
from agent.core.domain.model_messages import ToolCall
from agent.core.domain.multi_agent import Answered, AskOutcome, Queued, Suspended
from agent.core.domain.streaming import (
    AgentStreamEvent,
    RunCancelled,
    RunCompleted,
    RunError,
    RunStarted,
    RunSuspended,
    StreamEvent,
    TextDelta,
    ToolResultEvent,
)
from agent.core.domain.tools import ALL_META_TOOL_NAMES
from agent.core.infrastructure.model import ModelCatalog
from agent.core.infrastructure.settings import StartupConfig

logger = logging.getLogger("agent.rpc")

JSONRPC_VERSION = "2.0"
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _serialize_stream_event(envelope: StreamEvent) -> dict[str, Any]:
    event_name, data = _event_body(envelope.payload)
    return {
        "session_id": envelope.session_id,
        "run_id": envelope.run_id,
        "event": event_name,
        "data": data,
    }


def _serialize_suspended_item(item: SuspendedItem) -> dict[str, Any]:
    if isinstance(item.request, PermissionRequest):
        return {
            "id": item.id,
            "tool_call_id": item.tool_call_id,
            "kind": item.kind,
            "permission_id": item.id,
            "session_id": item.request.session_id,
            "name": item.request.name,
            "arguments": dict(item.request.arguments),
            "allow_always": item.request.allow_always,
        }
    return {
        "id": item.id,
        "tool_call_id": item.tool_call_id,
        "kind": item.kind,
        "interruption_id": item.id,
        "session_id": item.request.session_id,
        "question": item.request.question,
        "options": list(item.request.options),
        "recommended": item.request.recommended,
    }


def _serialize_suspension(suspension: Suspension) -> dict[str, Any]:
    return {
        "suspend_id": suspension.id,
        "session_id": suspension.session_id,
        "notify_session_id": suspension.notify_session_id,
        "anchor_seq": suspension.anchor_seq,
        "items": [_serialize_suspended_item(item) for item in suspension.pending_items],
        "created_at": suspension.created_at.isoformat(),
    }


def _serialize_ask_outcome(session_id: str, outcome: AskOutcome) -> dict[str, Any]:
    if isinstance(outcome, Answered):
        return {
            "status": "answered",
            "session_id": session_id,
            "content": outcome.message.content,
        }
    if isinstance(outcome, Queued):
        return {"status": "queued", "session_id": outcome.session_id}
    if isinstance(outcome, Suspended):
        return {
            "status": "suspended",
            "session_id": outcome.session_id,
            "suspend_id": outcome.suspend_id,
            "items": [_serialize_suspended_item(item) for item in outcome.items],
        }
    raise _RpcError(ERR_INTERNAL, f"Unexpected ask outcome: {type(outcome).__name__}")


def _event_body(event: AgentStreamEvent) -> tuple[str, dict[str, Any]]:
    if isinstance(event, TextDelta):
        return "text_delta", {"content": event.content}
    if isinstance(event, ToolCall):
        return "tool_call", {
            "id": event.id,
            "name": event.name,
            "arguments": dict(event.arguments),
        }
    if isinstance(event, ToolResultEvent):
        return "tool_result", {
            "tool_call_id": event.call.id,
            "name": event.call.name,
            "arguments": dict(event.call.arguments),
            "content": event.content,
        }
    if isinstance(event, PermissionRequest):
        return "permission_request", {
            "permission_id": event.interruption_id,
            "session_id": event.session_id,
            "tool_call_id": event.tool_call_id,
            "name": event.name,
            "arguments": dict(event.arguments),
            "allow_always": event.allow_always,
        }
    if isinstance(event, AskUserRequest):
        return "ask_user_request", {
            "interruption_id": event.interruption_id,
            "session_id": event.session_id,
            "question": event.question,
            "options": list(event.options),
            "recommended": event.recommended,
        }
    if isinstance(event, RunStarted):
        return "run_started", {}
    if isinstance(event, RunCompleted):
        return "run_completed", {"content": event.message.content}
    if isinstance(event, RunSuspended):
        return "run_suspended", {
            "suspend_id": event.suspend_id,
            "interruptions": [
                {"event": _event_body(req)[0], "data": _event_body(req)[1]}
                for req in event.interruptions
            ],
        }
    if isinstance(event, RunCancelled):
        return "run_cancelled", {}
    if isinstance(event, RunError):
        return "run_error", {"code": event.code, "message": event.message}
    return "unknown", {}


def _merged_interval_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    """合并可能重叠的单调时钟区间，返回真实墙钟累计秒数（并发工具/子代理不重复累加）。"""

    valid = sorted((start, end) for start, end in intervals if end > start)
    if not valid:
        return 0.0
    total = 0.0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


class AgentRpcServer:
    """传输无关的 JSON-RPC 2.0 服务端核心（可接 stdio，也可在测试中直连内存管道）。"""

    def __init__(
        self,
        bootstrap: AgentBootstrap,
        *,
        write_line: Callable[[str], None],
    ) -> None:
        self._bootstrap = bootstrap
        self._write_line = write_line
        self._write_lock = threading.Lock()
        self._unsubscribes: dict[str, Callable[[], None]] = {}
        self._inflight: set[asyncio.Task[None]] = set()
        self._shutdown_event = asyncio.Event()
        self._timing_registered = False
        self._active_asks = 0
        self._inflight_llm: dict[str, float] = {}
        self._inflight_tools: dict[str, float] = {}
        self._llm_intervals: list[tuple[float, float]] = []
        self._tool_intervals: list[tuple[float, float]] = []

    def _send(self, payload: Mapping[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with self._write_lock:
            self._write_line(line)

    def _send_result(self, req_id: Any, result: Any) -> None:
        self._send({"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        self._send(
            {
                "jsonrpc": JSONRPC_VERSION,
                "id": req_id,
                "error": {"code": code, "message": message},
            }
        )

    def _send_event(self, envelope: StreamEvent) -> None:
        try:
            self._send(
                {
                    "jsonrpc": JSONRPC_VERSION,
                    "method": "event",
                    "params": _serialize_stream_event(envelope),
                }
            )
        except Exception:  # noqa: BLE001
            logger.exception("Failed to send RPC event notification")

    async def start(self) -> None:
        await self._bootstrap.start()
        await self._register_timing_hooks()

    async def _register_timing_hooks(self) -> None:
        """在 HookBus 最贴近模型与工具调用的边界挂轻量计时，不侵入 agent/core 内核。"""

        if self._timing_registered or self._bootstrap is None:
            return
        bus = await self._bootstrap.container.get(HookBus)

        async def _on_before_model(ctx: BeforeModelHookContext) -> None:
            self._inflight_llm[ctx.session_id] = time.monotonic()

        async def _on_after_model(ctx: AfterModelHookContext) -> None:
            started = self._inflight_llm.pop(ctx.session_id, None)
            if started is not None:
                self._llm_intervals.append((started, time.monotonic()))

        async def _on_before_tool(ctx: BeforeToolHookContext) -> None:
            self._inflight_tools[ctx.call.id] = time.monotonic()

        async def _on_after_tool(ctx: AfterToolHookContext) -> None:
            started = self._inflight_tools.pop(ctx.call.id, None)
            if started is not None:
                self._tool_intervals.append((started, time.monotonic()))

        bus.before_model(_on_before_model, priority=10_000, name="rpc.timing.before_model")
        bus.after_model(_on_after_model, priority=-10_000, name="rpc.timing.after_model")
        bus.before_tool(_on_before_tool, priority=10_000, name="rpc.timing.before_tool")
        bus.after_tool(_on_after_tool, priority=-10_000, name="rpc.timing.after_tool")
        self._timing_registered = True

    def _finalize_inflight_timings(self) -> None:
        """在 ask 结束/取消/异常时收口尚未关闭的区间，防止中断时的模型等待被误算作框架开销。"""

        now = time.monotonic()
        for started in self._inflight_llm.values():
            self._llm_intervals.append((started, now))
        self._inflight_llm.clear()
        for started in self._inflight_tools.values():
            self._tool_intervals.append((started, now))
        self._inflight_tools.clear()

    async def stop(self) -> None:
        for task in list(self._inflight):
            if not task.done():
                task.cancel()
        if self._inflight:
            await asyncio.gather(*self._inflight, return_exceptions=True)
        self._inflight.clear()
        for unsub in list(self._unsubscribes.values()):
            with contextlib.suppress(Exception):
                unsub()
        self._unsubscribes.clear()
        await self._bootstrap.stop()

    def handle_raw_line(self, raw_line: str) -> None:
        """解析一行 NDJSON 请求并投递到独立后台任务并发执行。"""

        text = raw_line.strip()
        if not text:
            return
        try:
            message = json.loads(text)
        except json.JSONDecodeError as exc:
            self._send_error(None, ERR_PARSE, f"Invalid JSON: {exc}")
            return
        if not isinstance(message, dict):
            self._send_error(None, ERR_INVALID_REQUEST, "Request must be a JSON object")
            return

        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")
        if not isinstance(method, str) or not method.strip():
            self._send_error(req_id, ERR_INVALID_REQUEST, "Missing or invalid 'method'")
            return
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            self._send_error(req_id, ERR_INVALID_PARAMS, "'params' must be a JSON object")
            return

        task = asyncio.create_task(self._dispatch_task(req_id, method, params))
        self._inflight.add(task)
        task.add_done_callback(self._inflight.discard)

    async def _dispatch_task(
        self,
        req_id: Any,
        method: str,
        params: dict[str, Any],
    ) -> None:
        try:
            result = await self._dispatch(method, params)
            if req_id is not None:
                self._send_result(req_id, result)
        except _RpcError as exc:
            if req_id is not None:
                self._send_error(req_id, exc.code, exc.message)
        except DomainValidationError as exc:
            if req_id is not None:
                self._send_error(req_id, ERR_INVALID_PARAMS, str(exc))
        except asyncio.CancelledError:
            if req_id is not None:
                self._send_error(req_id, ERR_INTERNAL, "Request cancelled")
        except Exception as exc:  # noqa: BLE001
            logger.exception("RPC method %s failed", method)
            if req_id is not None:
                self._send_error(req_id, ERR_INTERNAL, str(exc))

    async def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method in ("initialize", "health"):
            catalog = await self._bootstrap.container.get(ModelCatalog)
            try:
                version = importlib.metadata.version("anna-agent")
            except importlib.metadata.PackageNotFoundError:
                version = "0.1.0"
            return {
                "status": "ok",
                "version": version,
                "model_id": catalog.current_id,
                "models": [
                    {"id": info.model_id, "name": info.name}
                    for info in catalog.list_models()
                ],
            }

        if method == "model/select":
            model_id = str(params.get("model_id") or "").strip()
            if not model_id:
                raise _RpcError(ERR_INVALID_PARAMS, "model_id is required")
            catalog = await self._bootstrap.container.get(ModelCatalog)
            chosen = catalog.select_model(model_id)
            profile = catalog.current_profile()
            return {"model_id": chosen, "name": profile.name}

        if method == "session/create":
            title = str(params.get("title") or "RPC Session").strip() or "RPC Session"
            raw_tools = params.get("allowed_tools")
            if raw_tools is None:
                allowed = tuple(ALL_META_TOOL_NAMES)
            elif isinstance(raw_tools, list) and all(isinstance(t, str) for t in raw_tools):
                allowed = tuple(raw_tools)
            else:
                raise _RpcError(ERR_INVALID_PARAMS, "allowed_tools must be a list of strings")
            subscribe = bool(params.get("subscribe", True))
            sessions = await self._bootstrap.container.get(SessionService)
            session = await sessions.create(title=title, allowed_tools=allowed)
            if subscribe:
                await self._subscribe_session(session.id)
            return {
                "session_id": session.id,
                "title": session.title,
                "allowed_tools": list(session.allowed_tools),
            }

        if method == "session/subscribe":
            sid = str(params.get("session_id") or "").strip()
            if not sid:
                raise _RpcError(ERR_INVALID_PARAMS, "session_id is required")
            await self._subscribe_session(sid)
            return {"subscribed": True, "session_id": sid}

        if method == "session/metrics":
            return await self._collect_metrics()

        if method == "agent/ask":
            sid = str(params.get("session_id") or "").strip()
            question = str(params.get("question") or "")
            sender = str(params.get("sender") or "rpc_client")
            if not sid or not question.strip():
                raise _RpcError(ERR_INVALID_PARAMS, "session_id and question are required")
            service = await self._bootstrap.container.get(AgentService)
            self._active_asks += 1
            try:
                outcome = await service.ask(session_id=sid, question=question, sender=sender)
            finally:
                self._active_asks -= 1
                if self._active_asks == 0:
                    self._finalize_inflight_timings()
            return _serialize_ask_outcome(sid, outcome)

        if method == "agent/resume":
            suspend_id = str(params.get("suspend_id") or "").strip()
            raw_responses = params.get("responses")
            sender = str(params.get("sender") or "rpc_client")
            if not suspend_id or not isinstance(raw_responses, Mapping):
                raise _RpcError(
                    ERR_INVALID_PARAMS,
                    "suspend_id and responses (object) are required",
                )
            service = await self._bootstrap.container.get(AgentService)
            self._active_asks += 1
            try:
                outcome = await service.resume(
                    suspend_id=suspend_id,
                    responses=raw_responses,
                    sender=sender,
                )
            finally:
                self._active_asks -= 1
                if self._active_asks == 0:
                    self._finalize_inflight_timings()
            session_id = (
                outcome.message.session_id
                if isinstance(outcome, Answered)
                else outcome.session_id
            )
            return _serialize_ask_outcome(session_id, outcome)

        if method == "suspension/list":
            sid = str(params.get("session_id") or "").strip()
            if not sid:
                raise _RpcError(ERR_INVALID_PARAMS, "session_id is required")
            service = await self._bootstrap.container.get(AgentService)
            items = await service.list_suspensions(session_id=sid)
            return {
                "session_id": sid,
                "suspensions": [_serialize_suspension(item) for item in items],
            }

        if method == "agent/cancel":
            sid = str(params.get("session_id") or "").strip()
            sender = str(params.get("sender") or "rpc_client")
            if not sid:
                raise _RpcError(ERR_INVALID_PARAMS, "session_id is required")
            service = await self._bootstrap.container.get(AgentService)
            await service.cancel(session_id=sid, sender=sender)
            return {"cancelled": True, "session_id": sid}

        if method == "shutdown":
            asyncio.get_running_loop().call_soon(self._shutdown_event.set)
            return {"status": "shutting_down"}

        raise _RpcError(ERR_METHOD_NOT_FOUND, f"Unknown RPC method: {method}")

    async def _subscribe_session(self, session_id: str) -> None:
        if session_id in self._unsubscribes:
            return
        hub = await self._bootstrap.container.get(AgentStreamHubPort)
        self._unsubscribes[session_id] = hub.subscribe(session_id, self._send_event)

    async def _collect_metrics(self) -> dict[str, Any]:
        session_service = await self._bootstrap.container.get(SessionService)
        sessions = await session_service.list()
        subagent_count = sum(1 for s in sessions if s.main_session_id is not None)
        model_calls = 0
        compactions = 0
        in_total = 0
        out_total = 0
        tok_total = 0
        cached_total = 0
        reasoning_total = 0
        usage_seen = 0
        cached_seen = 0
        reasoning_seen = 0

        for sess in sessions:
            history = await session_service.history(sess.id)
            for msg in history:
                kind = str(msg.metadata.get("kind") or "")
                if kind in (MessageKind.SUMMARY.value, MessageKind.MAINTENANCE.value):
                    compactions += 1
                if msg.role == "assistant":
                    model_calls += 1
                    usage = msg.metadata.get("usage")
                    if isinstance(usage, Mapping):
                        usage_seen += 1
                        in_total += int(usage.get("input_tokens") or 0)
                        out_total += int(usage.get("output_tokens") or 0)
                        tok_total += int(usage.get("total_tokens") or 0)
                        if usage.get("cached_input_tokens") is not None:
                            cached_seen += 1
                            cached_total += int(usage["cached_input_tokens"])
                        if usage.get("reasoning_tokens") is not None:
                            reasoning_seen += 1
                            reasoning_total += int(usage["reasoning_tokens"])

        now = time.monotonic()
        llm_intervals = list(self._llm_intervals) + [
            (started, now) for started in self._inflight_llm.values()
        ]
        tool_intervals = list(self._tool_intervals) + [
            (started, now) for started in self._inflight_tools.values()
        ]
        llm_wait = _merged_interval_seconds(llm_intervals)
        tool_exec = _merged_interval_seconds(tool_intervals)
        busy = _merged_interval_seconds(llm_intervals + tool_intervals)

        return {
            "model_calls": model_calls,
            "subagent_count": subagent_count,
            "compaction_count": compactions,
            "input_tokens": in_total if usage_seen > 0 else None,
            "output_tokens": out_total if usage_seen > 0 else None,
            "total_tokens": tok_total if usage_seen > 0 else None,
            "cached_input_tokens": cached_total if cached_seen > 0 else None,
            "reasoning_tokens": reasoning_total if reasoning_seen > 0 else None,
            "usage_complete": usage_seen > 0 and usage_seen == model_calls,
            "llm_wait_seconds": round(llm_wait, 3),
            "tool_exec_seconds": round(tool_exec, 3),
            "busy_seconds": round(busy, 3),
        }

    async def serve_stream(self, reader: asyncio.StreamReader) -> None:
        """从异步行流持续读取 NDJSON 请求，直至 EOF 或收到 ``shutdown``。"""

        await self.start()
        try:
            while not self._shutdown_event.is_set():
                read_task = asyncio.create_task(reader.readline())
                stop_task = asyncio.create_task(self._shutdown_event.wait())
                done, pending = await asyncio.wait(
                    {read_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                if stop_task in done:
                    break
                raw = read_task.result()
                if not raw:
                    break
                self.handle_raw_line(raw.decode("utf-8", errors="replace"))
        finally:
            await self.stop()


async def serve_stdio_rpc(
    *,
    config: StartupConfig | None = None,
    bootstrap: AgentBootstrap | None = None,
    protocol_out: TextIO | None = None,
) -> None:
    """将 ``AgentBootstrap`` 绑定到当前进程的 stdin/stdout，提供 JSON-RPC 2.0 服务。"""

    # 独占真实 stdout 给 JSON-RPC 帧；后续任何 print/logging 一律写 stderr。
    real_out = protocol_out if protocol_out is not None else sys.stdout
    if protocol_out is None:
        sys.stdout = sys.stderr

    def _write_line(line: str) -> None:
        real_out.write(line + "\n")
        real_out.flush()

    boot = bootstrap if bootstrap is not None else AgentBootstrap(config)
    server = AgentRpcServer(boot, write_line=_write_line)

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=16 * 1024 * 1024)
    protocol = asyncio.StreamReaderProtocol(reader)
    await loop.connect_read_pipe(lambda: protocol, sys.stdin)

    await server.serve_stream(reader)


__all__ = [
    "AgentRpcServer",
    "JSONRPC_VERSION",
    "serve_stdio_rpc",
]
