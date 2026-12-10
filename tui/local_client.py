"""进程内传输:把 Agent 运行时直接嵌进 CLI。

一个专用线程(``cli.runtime_thread``)持有 asyncio 事件循环与
``AgentBootstrap`` 启停序列;同步方法经 ``run_coroutine_threadsafe`` 进入
独立请求作用域执行一次服务调用。返回形状即本项目的传输契约
(``cli.payloads`` 的 dict 载荷、JSON-safe 字段、时间戳 isoformat),UI 层
只认这一份形状;失败统一经 ``cli.errors`` 翻译成 ``AgentApiError``。

本文件保留编排部分:服务调用、会话驾驶权与会话级事件监听订阅。
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from collections.abc import Callable
from typing import Any

from agent.core.application.ports.runtime.stream import AgentStreamHubPort
from agent.core.application.services.agent_service import AgentService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.multi_agent import Answered, AskOutcome, Queued, Suspended
from agent.core.domain.streaming import StreamEvent
from agent.core.domain.tools import ALL_META_TOOL_NAMES
from agent.core.infrastructure.lock_service import FileLockService
from agent.core.infrastructure.settings import StartupConfig
from agent.exceptions import LockBusyError
from agent.modules.context.application.ports import ContextManagerPort
from agent.modules.mcp.application.ports import McpRegistryPort
from agent.modules.skills.application.ports import SkillCatalogPort
from tui.errors import translate
from tui.helpers import silence_background_loggers
from tui.payloads import (
    message_payload,
    session_payload,
    stream_event_payload,
    suspended_item_payload,
    suspension_payload,
)
from tui.ports import AgentApiError
from tui.runtime_thread import AgentRuntimeThread


class LocalApiClient:
    """``AgentClientPort`` 的进程内实现(嵌入式后端)。"""

    def __init__(self, config: StartupConfig | None = None) -> None:
        silence_background_loggers()
        self._config = config if config is not None else StartupConfig.load()
        # 运行时线程在第一次服务调用时才拉起:UI 允许"构造但还没用"。
        self._runtime: AgentRuntimeThread | None = None
        self._runtime_lock = threading.Lock()
        self._closed = False
        self._close_lock = threading.Lock()
        # 驾驶权:UI 打开主会话时 checkout,切走/退出时 release;子会话经父主
        # 会话传递保护,不单独签出。跨进程互斥由锁服务负责,这里只记"本窗口
        # 已签出过哪些会话",让同一窗口重开同一会话保持幂等。
        self._lock_service = FileLockService(self._config.runtime.session_lock_dir)
        self._checked_out: set[str] = set()
        self._checkout_lock = threading.Lock()
        self._unsubscribes: set[Callable[[], None]] = set()
        self._unsubscribes_lock = threading.Lock()

    # -- 通用调度 -------------------------------------------------------

    def _ensure_runtime(self) -> AgentRuntimeThread:
        with self._runtime_lock:
            if self._runtime is None:
                self._runtime = AgentRuntimeThread(self._config)
            return self._runtime

    def _call(
        self,
        port: type,
        invoke: Callable[[Any], Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        runtime = self._ensure_runtime()

        async def _run() -> Any:
            service = await runtime.bootstrap.container.get(port)
            res = invoke(service)
            if inspect.isawaitable(res):
                return await res
            return res

        try:
            return runtime.submit(_run(), timeout)
        except AgentApiError:
            raise
        except Exception as exc:  # noqa: BLE001 - 边界翻译
            raise translate(exc) from exc

    # -- 驾驶权签出 ------------------------------------------------------

    def checkout(self, session_id: str) -> None:
        with self._checkout_lock:
            if session_id in self._checked_out:
                return
            try:
                self._lock_service.checkout(session_id)
            except LockBusyError as exc:
                raise AgentApiError(str(exc), status_code=409) from exc
            self._checked_out.add(session_id)

    def release(self, session_id: str) -> None:
        with self._checkout_lock:
            self._checked_out.discard(session_id)
        self._lock_service.release(session_id)

    # -- 传输面(与 AgentApiClient 同形状) ------------------------------

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        async def _noop() -> str:
            await asyncio.sleep(0)
            return "ok"

        try:
            self._ensure_runtime().submit(_noop(), timeout if timeout is not None else 5.0)
        except Exception as exc:  # noqa: BLE001
            raise translate(exc) from exc
        return {"status": "ok"}

    def list_sessions(self, *, timeout: float | None = None) -> list[dict[str, Any]]:
        async def _list(service: SessionService) -> list[dict[str, Any]]:
            return [session_payload(s) for s in await service.list()]

        return self._call(SessionService, _list, timeout=timeout)

    def get_session(self, session_id: str) -> dict[str, Any]:
        async def _get(service: SessionService) -> dict[str, Any]:
            return session_payload(await service.get(session_id))

        return self._call(SessionService, _get)

    def create_session(
        self,
        title: str | None = None,
        allowed_tools: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_title = title.strip() if title and title.strip() else None
        tools = tuple(allowed_tools) if allowed_tools is not None else tuple(ALL_META_TOOL_NAMES)

        async def _create(service: SessionService) -> dict[str, Any]:
            session = await service.create(title=clean_title or "New Chat", allowed_tools=tools)
            return session_payload(session)

        return self._call(SessionService, _create)

    def rename_session(self, session_id: str, title: str) -> dict[str, Any]:
        async def _rename(service: SessionService) -> dict[str, Any]:
            return session_payload(await service.rename(session_id=session_id, title=title))

        return self._call(SessionService, _rename)

    def resume_session(
        self,
        session_id: str,
        title: str | None = None,
        parent_last_seq: int | None = None,
    ) -> dict[str, Any]:
        async def _resume(service: SessionService) -> dict[str, Any]:
            session = await service.resume(
                session_id=session_id,
                title=title,
                parent_last_seq=parent_last_seq,
            )
            return session_payload(session)

        return self._call(SessionService, _resume)

    def delete_session(self, session_id: str) -> None:
        async def _delete(service: SessionService) -> None:
            await service.delete(session_id)

        self._call(SessionService, _delete)

    def compact_session(self, session_id: str) -> dict[str, Any]:
        async def _compact(service: ContextManagerPort) -> dict[str, Any]:
            result = await service.compact_session(session_id)
            return {
                "session_id": result.session_id,
                "status": result.status,
                "kind": result.kind,
                "checkpoint_message_id": result.checkpoint_message_id,
                "estimated_tokens_before": result.estimated_tokens_before,
                "estimated_tokens_after": result.estimated_tokens_after,
                "message": result.message,
            }

        return self._call(ContextManagerPort, _compact)

    def list_messages(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        async def _history(service: SessionService) -> list[dict[str, Any]]:
            messages = await service.history(session_id)
            return [message_payload(m) for m in messages if getattr(m, "role", "") != "system"]

        return self._call(SessionService, _history, timeout=timeout)

    @staticmethod
    def _outcome_payload(outcome: AskOutcome) -> dict[str, Any]:
        if isinstance(outcome, Answered):
            return message_payload(outcome.message)
        if isinstance(outcome, Queued):
            return {"status": "queued", "session_id": outcome.session_id}
        if isinstance(outcome, Suspended):
            return {
                "status": "suspended",
                "session_id": outcome.session_id,
                "suspend_id": outcome.suspend_id,
                "items": [suspended_item_payload(item) for item in outcome.items],
            }
        raise AgentApiError("未知问答结果类型", status_code=500)

    def ask(self, session_id: str, question: str) -> dict[str, Any]:
        async def _ask(service: AgentService) -> dict[str, Any]:
            outcome = await service.ask(
                session_id=session_id,
                question=question,
                sender="user",
            )
            return self._outcome_payload(outcome)

        return self._call(AgentService, _ask, timeout=600.0)

    def resume(
        self,
        suspend_id: str,
        responses: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        normalized_id = suspend_id.strip()
        if not normalized_id:
            raise AgentApiError("suspend_id 不能为空", status_code=400)
        if not isinstance(responses, dict):
            raise AgentApiError("responses 必须是字典", status_code=400)

        async def _resume(service: AgentService) -> dict[str, Any]:
            outcome = await service.resume(
                suspend_id=normalized_id,
                responses=responses,
                sender="user",
            )
            return self._outcome_payload(outcome)

        return self._call(AgentService, _resume, timeout=600.0)

    def list_suspensions(self, session_id: str) -> list[dict[str, Any]]:
        normalized_id = session_id.strip()
        if not normalized_id:
            raise AgentApiError("session_id 不能为空", status_code=400)

        async def _list(service: AgentService) -> list[dict[str, Any]]:
            rows = await service.list_suspensions(session_id=normalized_id)
            return [suspension_payload(row) for row in rows]

        return self._call(AgentService, _list)

    def subscribe(
        self,
        session_id: str,
        callback: Callable[[dict[str, Any]], None],
    ) -> Callable[[], None]:
        """按 ``session_id`` 注册流式事件监听回调，返回幂等的注销函数。"""

        normalized_id = session_id.strip()
        if not normalized_id:
            raise AgentApiError("session_id 不能为空", status_code=400)

        def _forward(event: StreamEvent) -> None:
            callback(stream_event_payload(event))

        def _subscribe(hub: AgentStreamHubPort) -> Callable[[], None]:
            return hub.subscribe(normalized_id, _forward)

        raw_unsub = self._call(AgentStreamHubPort, _subscribe)

        def _unsubscribe() -> None:
            with self._unsubscribes_lock:
                self._unsubscribes.discard(_unsubscribe)
            raw_unsub()

        with self._unsubscribes_lock:
            self._unsubscribes.add(_unsubscribe)
        return _unsubscribe

    def cancel(self, session_id: str) -> None:
        normalized_id = session_id.strip()
        if not normalized_id:
            raise AgentApiError("session_id 不能为空", status_code=400)

        async def _cancel(service: AgentService) -> None:
            await service.cancel(session_id=normalized_id, sender="user")

        self._call(AgentService, _cancel)

    def list_mcps(self) -> list[dict[str, Any]]:
        async def _list(registry: McpRegistryPort) -> list[dict[str, Any]]:
            return [
                {
                    "id": status.id,
                    "description": status.description,
                    "state": str(status.state),
                    "error": status.error,
                    "tool_count": status.tool_count,
                }
                for status in registry.list_statuses()
            ]

        return self._call(McpRegistryPort, _list)

    def retry_mcp(self, server_id: str) -> dict[str, Any]:
        async def _retry(registry: McpRegistryPort) -> dict[str, Any]:
            try:
                status = await registry.retry_async(server_id)
            except ValueError as exc:
                raise AgentApiError(str(exc), status_code=404) from exc
            return {
                "id": status.id,
                "description": status.description,
                "state": str(status.state),
                "error": status.error,
                "tool_count": status.tool_count,
            }

        return self._call(McpRegistryPort, _retry)

    def list_skills(self) -> list[dict[str, Any]]:
        async def _list(catalog: SkillCatalogPort) -> list[dict[str, Any]]:
            return [
                {
                    "name": status.name,
                    "description": status.description,
                    "path": status.path,
                    "state": str(status.state),
                    "error": status.error,
                }
                for status in catalog.list_statuses()
            ]

        return self._call(SkillCatalogPort, _list)

    def list_models(self) -> list[dict[str, Any]]:
        from agent.core.infrastructure.model import ModelCatalog

        async def _list(catalog: ModelCatalog) -> list[dict[str, Any]]:
            return [
                {"id": info.model_id, "name": info.name}
                for info in catalog.list_models()
            ]

        return self._call(ModelCatalog, _list)

    def get_current_model(self) -> dict[str, Any]:
        from agent.core.infrastructure.model import ModelCatalog

        async def _get(catalog: ModelCatalog) -> dict[str, Any]:
            profile = catalog.current_profile()
            return {"id": catalog.current_id, "name": profile.name}

        return self._call(ModelCatalog, _get)

    def select_model(self, model_id: str) -> dict[str, Any]:
        from agent.core.infrastructure.model import ModelCatalog

        async def _select(catalog: ModelCatalog) -> dict[str, Any]:
            chosen = catalog.select_model(model_id)
            profile = catalog.current_profile()
            return {"id": chosen, "name": profile.name}

        return self._call(ModelCatalog, _select)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        with self._unsubscribes_lock:
            unsubs = list(self._unsubscribes)
            self._unsubscribes.clear()
        for unsub in unsubs:
            try:
                unsub()
            except Exception:
                pass
        runtime = self._runtime
        if runtime is not None:
            runtime.shutdown()
        with self._checkout_lock:
            sessions = list(self._checked_out)
            self._checked_out.clear()
        for session_id in sessions:
            self._lock_service.release(session_id)


__all__ = ["LocalApiClient"]
