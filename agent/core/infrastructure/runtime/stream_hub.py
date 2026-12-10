"""进程内会话级流式事件订阅表：``session_id -> 同步监听回调``。

生命周期独立于单轮 ``ask``：消费者打开会话时 ``subscribe``，切走或退出时调用
返回的 ``unsubscribe``；一次运行结束只发结束事件，不会注销会话监听。
发布端直接同步调用 ``emit`` 广播强类型 :class:`StreamEvent`（无中间队列、无重复
序列化），由消费者自行决定如何跨线程投递与序列化。
当某会话失去最后一个监听器（退订或 ``close``）时，触发 ``on_disconnect`` 回调，
供外部消费者观测会话失联。
"""

from __future__ import annotations

import logging
import threading

from agent.core.application.ports.runtime.stream import (
    AgentStreamHubPort,
    DisconnectListener,
    StreamListener,
    Unsubscribe,
)
from agent.core.domain.streaming import AgentStreamEvent, StreamEvent

logger = logging.getLogger(__name__)


class StreamHub(AgentStreamHubPort):
    """按 ``session_id`` 保存活跃监听回调的线程安全分发器；APP 级单例。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: dict[str, dict[object, StreamListener]] = {}
        self._disconnect_listeners: dict[object, DisconnectListener] = {}
        self._closed = False

    def subscribe(self, session_id: str, listener: StreamListener) -> Unsubscribe:
        """为会话注册监听回调；返回幂等的退订函数。"""

        normalized = session_id.strip()
        if not normalized:
            raise ValueError("session_id cannot be empty")
        token = object()
        with self._lock:
            if self._closed:
                return lambda: None
            bucket = self._listeners.setdefault(normalized, {})
            bucket[token] = listener

        def _unsubscribe() -> None:
            became_empty = False
            with self._lock:
                bucket = self._listeners.get(normalized)
                if bucket is None or token not in bucket:
                    return
                del bucket[token]
                if not bucket:
                    del self._listeners[normalized]
                    became_empty = True
            if became_empty:
                self._notify_disconnected(normalized)

        return _unsubscribe

    def on_disconnect(self, listener: DisconnectListener) -> Unsubscribe:
        """注册“会话失去全部监听器”回调；返回幂等的注销函数。"""

        token = object()
        with self._lock:
            if self._closed:
                return lambda: None
            self._disconnect_listeners[token] = listener

        def _remove() -> None:
            with self._lock:
                self._disconnect_listeners.pop(token, None)

        return _remove

    def has_subscribers(self, session_id: str) -> bool:
        normalized = session_id.strip()
        with self._lock:
            return not self._closed and bool(self._listeners.get(normalized))

    def emit(
        self,
        session_id: str,
        event: AgentStreamEvent,
        *,
        run_id: str | None = None,
    ) -> bool:
        """向会话当前监听器同步广播事件；至少投递成功一个监听器时返回 ``True``。"""

        normalized = session_id.strip()
        with self._lock:
            if self._closed:
                return False
            bucket = self._listeners.get(normalized)
            if not bucket:
                return False
            listeners = tuple(bucket.values())

        envelope = StreamEvent(session_id=normalized, payload=event, run_id=run_id)
        delivered = False
        for listener in listeners:
            try:
                listener(envelope)
                delivered = True
            except Exception:
                logger.exception(
                    "Stream listener failed: session_id=%s payload=%s",
                    normalized,
                    type(event).__name__,
                )
        return delivered

    def close(self) -> None:
        """关闭 Hub，清空所有监听并通知全部曾有订阅的会话已失联。"""

        with self._lock:
            if self._closed:
                return
            self._closed = True
            session_ids = tuple(self._listeners.keys())
            self._listeners.clear()
            disconnect_listeners = tuple(self._disconnect_listeners.values())
            self._disconnect_listeners.clear()

        for session_id in session_ids:
            for callback in disconnect_listeners:
                try:
                    callback(session_id)
                except Exception:
                    logger.exception(
                        "Disconnect listener failed on close: session_id=%s",
                        session_id,
                    )
        logger.debug("Stream hub closed: sessions=%s", len(session_ids))

    def _notify_disconnected(self, session_id: str) -> None:
        with self._lock:
            callbacks = tuple(self._disconnect_listeners.values())
        for callback in callbacks:
            try:
                callback(session_id)
            except Exception:
                logger.exception(
                    "Disconnect listener failed: session_id=%s", session_id
                )


__all__ = ["StreamHub"]
