"""StreamHub 的会话级同步回调订阅、强类型事件广播、注销与失联通知语义。"""

from __future__ import annotations

from unittest import TestCase

from agent.core.domain.model_messages import ToolCall
from agent.core.domain.streaming import (
    RunStarted,
    StreamEvent,
    TextDelta,
    ToolResultEvent,
)
from agent.core.infrastructure.runtime.stream_hub import StreamHub


class StreamHubTests(TestCase):
    def test_subscribe_receives_typed_events_with_session_and_run_id(self) -> None:
        hub = StreamHub()
        received: list[StreamEvent] = []
        unsubscribe = hub.subscribe("s1", received.append)

        call = ToolCall(id="c1", name="echo", arguments={"name": "x"})
        result = ToolResultEvent(call=ToolCall(id="c1", name="echo", arguments={}), content="hi")

        self.assertTrue(hub.emit("s1", RunStarted(), run_id="run-1"))
        self.assertTrue(hub.emit("s1", TextDelta(content="你好"), run_id="run-1"))
        self.assertTrue(hub.emit("s1", call, run_id="run-1"))
        self.assertTrue(hub.emit("s1", result, run_id="run-1"))

        self.assertEqual(
            [
                StreamEvent(session_id="s1", run_id="run-1", payload=RunStarted()),
                StreamEvent(session_id="s1", run_id="run-1", payload=TextDelta(content="你好")),
                StreamEvent(session_id="s1", run_id="run-1", payload=call),
                StreamEvent(session_id="s1", run_id="run-1", payload=result),
            ],
            received,
        )
        unsubscribe()

    def test_unknown_session_has_no_subscribers(self) -> None:
        hub = StreamHub()

        self.assertFalse(hub.has_subscribers("missing"))
        self.assertFalse(hub.emit("missing", TextDelta(content="lost")))

    def test_emit_routes_by_session_and_reports_delivery(self) -> None:
        hub = StreamHub()
        received: list[StreamEvent] = []
        hub.subscribe("s1", received.append)

        self.assertTrue(hub.emit("s1", TextDelta(content="hello"), run_id="r1"))
        self.assertFalse(hub.emit("missing", TextDelta(content="lost")))
        self.assertEqual(1, len(received))
        self.assertEqual(TextDelta(content="hello"), received[0].payload)
        self.assertEqual("r1", received[0].run_id)

    def test_unsubscribe_is_idempotent_and_fires_disconnect_when_last_leaves(self) -> None:
        hub = StreamHub()
        disconnected: list[str] = []
        hub.on_disconnect(disconnected.append)

        first: list[StreamEvent] = []
        second: list[StreamEvent] = []
        unsub1 = hub.subscribe("s1", first.append)
        unsub2 = hub.subscribe("s1", second.append)

        unsub1()
        self.assertEqual([], disconnected)
        self.assertTrue(hub.has_subscribers("s1"))

        unsub2()
        unsub2()  # 幂等
        self.assertEqual(["s1"], disconnected)
        self.assertFalse(hub.has_subscribers("s1"))
        self.assertFalse(hub.emit("s1", TextDelta(content="after")))

    def test_sessions_are_isolated(self) -> None:
        hub = StreamHub()
        first: list[StreamEvent] = []
        second: list[StreamEvent] = []
        hub.subscribe("s1", first.append)
        hub.subscribe("s2", second.append)

        hub.emit("s1", TextDelta(content="a"), run_id="r1")
        hub.emit("s2", TextDelta(content="b"), run_id="r2")

        self.assertEqual([TextDelta(content="a")], [e.payload for e in first])
        self.assertEqual([TextDelta(content="b")], [e.payload for e in second])

    def test_failing_listener_does_not_block_other_listeners(self) -> None:
        hub = StreamHub()
        good: list[StreamEvent] = []

        def _bad(_ev: StreamEvent) -> None:
            raise RuntimeError("ui callback boom")

        hub.subscribe("s1", _bad)
        hub.subscribe("s1", good.append)

        self.assertTrue(hub.emit("s1", TextDelta(content="ok")))
        self.assertEqual(1, len(good))

    def test_high_volume_emit_succeeds_without_blocking(self) -> None:
        hub = StreamHub()
        received: list[StreamEvent] = []
        hub.subscribe("s1", received.append)

        for index in range(1000):
            hub.emit("s1", TextDelta(content=str(index)), run_id="r1")

        self.assertEqual(1000, len(received))

    def test_close_notifies_disconnect_and_rejects_new_subscriptions(self) -> None:
        hub = StreamHub()
        disconnected: list[str] = []
        hub.on_disconnect(disconnected.append)
        hub.subscribe("s1", lambda _ev: None)

        hub.close()

        self.assertEqual(["s1"], disconnected)
        self.assertFalse(hub.has_subscribers("s1"))
        self.assertFalse(hub.emit("s1", TextDelta(content="late")))
        unsub = hub.subscribe("s2", lambda _ev: None)
        self.assertFalse(hub.has_subscribers("s2"))
        unsub()
