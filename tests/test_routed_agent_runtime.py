"""Unit tests for the RoutedAgent actor, AgentFactory, and AgentRuntimeManager."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agent.core.application.graph.agent_graph import AgentGraphExecutionError
from agent.core.application.ports.runtime import AgentMessageBusPort, AgentRuntimePort
from agent.core.application.services.agent_service import AgentService
from agent.core.domain.entities import Session
from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.messages import Message, MessageKind
from agent.core.domain.multi_agent import (
    MAIN_AGENT_NAME,
    AgentMessage,
    AgentStatus,
    Answered,
    CancelMessage,
    Queued,
)
from agent.core.infrastructure.model import ModelProviderError
from agent.core.infrastructure.runtime import (
    AgentRuntimeManager,
    AsyncMessageBus,
    RoutedAgent,
)
from agent.core.infrastructure.runtime.stream_hub import StreamHub
from agent.exceptions import AgentExecutionError, AgentInternalError


def _assistant_message(session_id: str, content: str, *, seq: int = 2) -> Message:
    return Message(
        id="msg-final",
        session_id=session_id,
        seq=seq,
        role="assistant",
        content=content,
        metadata={"kind": MessageKind.ASSISTANT_ANSWER},
    )


class _StubMetaTools:
    def get_tools(self, allowed_tools: tuple[str, ...] = ()) -> tuple[Any, ...]:
        return ()

    @property
    def tools(self) -> tuple[Any, ...]:
        return ()


def _build_agent_services(
    *,
    session: Session,
    assistant: Message,
    graph_delay: float = 0.0,
    fail_graph: bool = False,
    sent_to_main: bool = False,
) -> dict[str, Any]:
    message_service = AsyncMock()
    session_service = AsyncMock()
    session_service.get.return_value = session
    session_service.history.return_value = [assistant]
    meta_tools = _StubMetaTools()

    graph = AsyncMock()

    async def _ainvoke(**_kwargs: Any) -> dict[str, Any]:
        if graph_delay:
            await asyncio.sleep(graph_delay)
        if fail_graph:
            raise RuntimeError("graph exploded")
        return {
            "turns": 1,
            "sent_to_main": sent_to_main,
        }

    graph.ainvoke.side_effect = _ainvoke

    bus = AsyncMock(spec=AgentMessageBusPort)
    bus.get_status.return_value = AgentStatus.IDLE
    return {
        "message_service": message_service,
        "session_service": session_service,
        "meta_tools": meta_tools,
        "graph": graph,
        "bus": bus,
        "stream_hub": StreamHub(),
    }


def _make_agent(session_id: str, deps: dict[str, Any]) -> RoutedAgent:
    return RoutedAgent(session_id=session_id, **deps)


class AgentServiceRoutingTests(IsolatedAsyncioTestCase):
    async def test_ask_wraps_question_into_agent_message_for_main_agent(self) -> None:
        expected = _assistant_message("sess-1", "Processed answer")
        runtime = AsyncMock(spec=AgentRuntimePort)
        runtime.send_message.return_value = Answered(message=expected)
        service = AgentService(runtime=runtime)
        res = await service.ask(session_id="sess-1", question="What is 2+2?", sender="alice")

        self.assertEqual("Processed answer", res.message.content)
        called_msg: AgentMessage = runtime.send_message.call_args[0][0]
        self.assertEqual("What is 2+2?", called_msg.content)
        self.assertEqual("alice", called_msg.sender)
        self.assertEqual(MAIN_AGENT_NAME, called_msg.recipient)
        self.assertEqual("sess-1", called_msg.session_id)

    async def test_ask_rejects_empty_question(self) -> None:
        service = AgentService(runtime=AsyncMock())
        with self.assertRaises(DomainValidationError):
            await service.ask(session_id="sess-1", question="   ", sender="user")

    async def test_cancel_wraps_into_cancel_message_for_main_agent(self) -> None:
        runtime = AsyncMock(spec=AgentRuntimePort)
        service = AgentService(runtime=runtime)
        await service.cancel(session_id="sess-1", sender="alice")

        called_msg: CancelMessage = runtime.cancel.call_args[0][0]
        self.assertIsInstance(called_msg, CancelMessage)
        self.assertEqual("sess-1", called_msg.session_id)
        self.assertEqual("alice", called_msg.sender)

    async def test_cancel_rejects_empty_session_id(self) -> None:
        service = AgentService(runtime=AsyncMock())
        with self.assertRaises(DomainValidationError):
            await service.cancel(session_id="  ", sender="user")


class RoutedAgentActorTests(IsolatedAsyncioTestCase):
    async def test_rpc_message_persists_and_returns_final_answer(self) -> None:
        session = Session.create(title="Main Test Session")
        assistant = _assistant_message(session.id, "Main agent response")
        deps = _build_agent_services(session=session, assistant=assistant)
        agent = _make_agent(session.id, deps)

        self.assertEqual(AgentStatus.IDLE, agent.status)
        request = AgentMessage(
            content="Hello",
            sender="user",
            session_id=session.id,
        )
        outcome = await agent.handle_message(request, is_rpc=True)

        assert isinstance(outcome, Answered)
        self.assertEqual("Main agent response", outcome.message.content)
        self.assertEqual(AgentStatus.IDLE, agent.status)
        deps["message_service"].add.assert_awaited_once()
        deps["graph"].ainvoke.assert_awaited_once()

    async def test_set_status_updates_actor_status(self) -> None:
        """set_status 原子更新 Actor 自身状态。"""
        session = Session.create(title="Main Test Session")
        deps = _build_agent_services(
            session=session, assistant=_assistant_message(session.id, "x")
        )
        agent = _make_agent(session.id, deps)

        self.assertEqual(AgentStatus.IDLE, agent.status)
        await agent.set_status(AgentStatus.RUNNING)
        self.assertEqual(AgentStatus.RUNNING, agent.status)
        await agent.set_status(AgentStatus.IDLE)
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_graph_receives_caller_session_id(self) -> None:
        """工具上下文的会话来源收敛为 caller_session_id（执行者自己的会话）。"""
        session = Session.create(title="owner-1_subagent_coder", main_session_id="owner-1")
        assistant = _assistant_message(session.id, "done")
        deps = _build_agent_services(session=session, assistant=assistant)
        agent = _make_agent(session.id, deps)
        request = AgentMessage(
            content="task",
            sender=MAIN_AGENT_NAME,
            recipient="coder",
            session_id=session.id,
        )
        await agent.handle_message(request)

        self.assertEqual(
            session.id,
            deps["graph"].ainvoke.call_args.kwargs["caller_session_id"],
        )
        self.assertEqual(
            session.main_session_id,
            deps["graph"].ainvoke.call_args.kwargs["main_session_id"],
        )
        self.assertTrue(deps["graph"].ainvoke.call_args.kwargs["is_subagent"])
        self.assertNotIn("model", deps["graph"].ainvoke.call_args.kwargs)
        self.assertNotIn("runtime", deps["graph"].ainvoke.call_args.kwargs)

    async def test_subagent_auto_delivers_result_when_not_reported(self) -> None:
        """子代理跑完图却没 send_message 给主控时，最终文本被自动兜底投递。"""

        session = Session.create(title="owner-1_subagent_coder", main_session_id="owner-1")
        assistant = _assistant_message(session.id, "the answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, sent_to_main=False
        )
        agent = _make_agent(session.id, deps)
        request = AgentMessage(
            content="task",
            sender=MAIN_AGENT_NAME,
            recipient="coder",
            session_id=session.id,
        )
        outcome = await agent.handle_message(request)

        # 子代理入口是事件语义（fire-and-forget）：无返回值。
        self.assertIsNone(outcome)
        runtime = deps["bus"]
        runtime.dispatch.assert_awaited_once()
        published = runtime.dispatch.call_args.args[0]
        self.assertEqual("the answer", published.content)
        self.assertEqual("coder", published.sender)
        self.assertEqual(MAIN_AGENT_NAME, published.recipient)
        self.assertEqual("owner-1", published.session_id)

    async def test_subagent_does_not_redeliver_when_already_reported(self) -> None:
        """子代理已 send_message 给主控（sent_to_main=True）时不重复投递。"""

        session = Session.create(title="owner-1_subagent_coder", main_session_id="owner-1")
        assistant = _assistant_message(session.id, "the answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, sent_to_main=True
        )
        agent = _make_agent(session.id, deps)
        request = AgentMessage(
            content="task",
            sender=MAIN_AGENT_NAME,
            recipient="coder",
            session_id=session.id,
        )
        outcome = await agent.handle_message(request)

        self.assertIsNone(outcome)
        deps["bus"].dispatch.assert_not_awaited()

    async def test_main_agent_never_auto_delivers(self) -> None:
        """主控（main_session_id 为 None）不走兜底投递路径。"""

        session = Session.create(title="Main Test Session")
        assistant = _assistant_message(session.id, "answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, sent_to_main=False
        )
        agent = _make_agent(session.id, deps)
        request = AgentMessage(
            content="hello",
            sender="user",
            session_id=session.id,
        )
        outcome = await agent.handle_message(request, is_rpc=True)

        assert isinstance(outcome, Answered)
        self.assertIsNone(deps["graph"].ainvoke.call_args.kwargs["main_session_id"])
        self.assertFalse(deps["graph"].ainvoke.call_args.kwargs["is_subagent"])
        deps["bus"].dispatch.assert_not_awaited()

    async def test_idle_main_agent_is_woken_by_event(self) -> None:
        """主控与子代理一致：IDLE 收到事件即驱动一轮，不再只入库。"""

        session = Session.create(title="Main Test Session")
        assistant = _assistant_message(session.id, "answer")
        deps = _build_agent_services(session=session, assistant=assistant)
        agent = _make_agent(session.id, deps)

        outcome = await agent.handle_message(
            AgentMessage(content="report", sender="coder", session_id=session.id)
        )

        self.assertIsNone(outcome)
        deps["graph"].ainvoke.assert_awaited_once()
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_running_main_agent_queues_event_and_drains_it(self) -> None:
        """主控在跑时收到事件：标记 QUEUED，当前轮结束后自动续跑。"""

        session = Session.create(title="Main Test Session")
        assistant = _assistant_message(session.id, "answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=0.05
        )
        agent = _make_agent(session.id, deps)

        first = asyncio.create_task(
            agent.handle_message(
                AgentMessage(content="ask", sender="user", session_id=session.id),
                is_rpc=True,
            )
        )
        await asyncio.sleep(0.01)
        outcome = await agent.handle_message(
            AgentMessage(content="report", sender="coder", session_id=session.id)
        )

        self.assertIsNone(outcome)
        self.assertEqual(AgentStatus.QUEUED, agent.status)
        first_outcome = await first
        assert isinstance(first_outcome, Answered)
        self.assertEqual(2, deps["graph"].ainvoke.call_count)
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_running_agent_accepts_second_rpc_as_queued(self) -> None:
        session = Session.create(title="Busy Session")
        assistant = _assistant_message(session.id, "slow answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=0.05
        )
        agent = _make_agent(session.id, deps)

        first_request = AgentMessage(
            content="first",
            sender="user",
            session_id=session.id,
        )
        second_request = AgentMessage(
            content="second",
            sender="user",
            session_id=session.id,
        )
        first = asyncio.create_task(
            agent.handle_message(first_request, is_rpc=True)
        )
        await asyncio.sleep(0.01)
        self.assertEqual(AgentStatus.RUNNING, agent.status)

        # RPC 调用方在等回复：本轮不会有回复，但消息必须已经入库。
        outcome = await agent.handle_message(second_request, is_rpc=True)

        self.assertEqual(Queued(session_id=session.id), outcome)
        self.assertEqual(2, deps["message_service"].add.await_count)
        self.assertEqual(1, deps["graph"].ainvoke.call_count)
        first_outcome = await first
        assert isinstance(first_outcome, Answered)
        self.assertEqual("slow answer", first_outcome.message.content)

    async def test_running_agent_still_accepts_events_as_none(self) -> None:
        session = Session.create(
            title="main-session_subagent_coder",
            main_session_id="main-session",
        )
        assistant = _assistant_message(session.id, "slow answer")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=0.05
        )
        agent = _make_agent(session.id, deps)

        first = asyncio.create_task(
            agent.handle_message(
                AgentMessage(
                    content="do the work",
                    sender=MAIN_AGENT_NAME,
                    recipient="coder",
                    session_id=session.id,
                ),
            )
        )
        await asyncio.sleep(0.01)
        self.assertEqual(AgentStatus.RUNNING, agent.status)

        # 事件投递（非 RPC）以 None 表示"已接收"；publish 方忽略返回值，绝不能抛。
        reply = await agent.handle_message(
            AgentMessage(
                content="clarifying follow-up",
                sender=MAIN_AGENT_NAME,
                recipient="coder",
                session_id=session.id,
            ),
        )

        self.assertIsNone(reply)
        self.assertEqual(2, deps["message_service"].add.await_count)
        await first

    async def test_running_agent_drains_queued_events_before_idle(self) -> None:
        """运行中收到事件时标记 QUEUED，当前轮结束后自动重走图驱动直到清空才变 IDLE。"""
        session = Session.create(
            title="main-session_subagent_coder",
            main_session_id="main-session",
        )
        assistant = _assistant_message(session.id, "sub reply")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=0.05
        )
        agent = _make_agent(session.id, deps)

        first_task = asyncio.create_task(
            agent.handle_message(
                AgentMessage(
                    content="first task",
                    sender=MAIN_AGENT_NAME,
                    recipient="coder",
                    session_id=session.id,
                ),
            )
        )
        await asyncio.sleep(0.01)
        self.assertEqual(AgentStatus.RUNNING, agent.status)

        # 中途进入第二条消息
        await agent.handle_message(
            AgentMessage(
                content="second task",
                sender=MAIN_AGENT_NAME,
                recipient="coder",
                session_id=session.id,
            ),
        )
        self.assertEqual(AgentStatus.QUEUED, agent.status)

        await first_task
        # 验证第二轮已被自动驱动，两轮结束后归位 IDLE
        self.assertEqual(2, deps["graph"].ainvoke.call_count)
        self.assertEqual(2, deps["message_service"].add.await_count)
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_failure_marks_agent_error_and_wraps_exception(self) -> None:
        session = Session.create(title="Broken Session")
        assistant = _assistant_message(session.id, "unused")
        deps = _build_agent_services(
            session=session, assistant=assistant, fail_graph=True
        )
        agent = _make_agent(session.id, deps)

        request = AgentMessage(
            content="boom",
            sender="user",
            session_id=session.id,
        )
        with self.assertRaises(AgentInternalError):
            await agent.handle_message(request, is_rpc=True)
        self.assertEqual(AgentStatus.ERROR, agent.status)

    async def test_upstream_failure_maps_to_agent_execution_error(self) -> None:
        """异常链上出现 ModelProviderError → AgentExecutionError（502 语义）。"""
        session = Session.create(title="Upstream Session")
        assistant = _assistant_message(session.id, "unused")
        deps = _build_agent_services(session=session, assistant=assistant)

        async def _upstream_failure(**_kwargs: Any) -> dict[str, Any]:
            raise AgentGraphExecutionError("graph failed") from ModelProviderError(
                "provider unavailable"
            )

        deps["graph"].ainvoke.side_effect = _upstream_failure
        agent = _make_agent(session.id, deps)

        request = AgentMessage(
            content="boom",
            sender="user",
            session_id=session.id,
        )
        with self.assertRaises(AgentExecutionError):
            await agent.handle_message(request, is_rpc=True)

    async def test_handle_cancel_interrupts_inflight_drive(self) -> None:
        """cancel 作用于本轮子 drive task：parked 的工作流被打断，主控 RPC 抛 CancelledError。"""

        session = Session.create(title="main")
        assistant = _assistant_message(session.id, "unused")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=5.0
        )
        deps["session_service"].list_by_main_session.return_value = []
        agent = _make_agent(session.id, deps)
        request = AgentMessage(content="go", sender="user", session_id=session.id)
        ask = asyncio.create_task(agent.handle_message(request, is_rpc=True))
        while agent._drive_task is None:
            await asyncio.sleep(0.01)

        await agent.handle_cancel()

        with self.assertRaises(asyncio.CancelledError):
            await ask
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_handle_cancel_cascades_to_running_children(self) -> None:
        """主控取消会向 RUNNING 子代理级联一条 CancelMessage（fire-and-forget）。"""

        main_sess = Session.create(title="main")
        coder_sess = Session.create(
            title=f"{main_sess.id}_subagent_coder", main_session_id=main_sess.id
        )
        assistant = _assistant_message(main_sess.id, "unused")
        deps = _build_agent_services(session=main_sess, assistant=assistant)
        deps["session_service"].list_by_main_session.return_value = [coder_sess]
        deps["bus"].get_status.side_effect = lambda sid: (
            AgentStatus.RUNNING if sid == coder_sess.id else AgentStatus.IDLE
        )
        agent = _make_agent(main_sess.id, deps)

        await agent.handle_cancel()

        runtime = deps["bus"]
        runtime.cancel.assert_awaited_once()
        sent = runtime.cancel.await_args
        self.assertIsInstance(sent.args[0], CancelMessage)
        self.assertEqual(coder_sess.id, sent.args[0].session_id)

    async def test_handle_cancel_cascades_to_queued_children(self) -> None:
        """QUEUED 状态的子代理也会收到取消级联。"""

        main_sess = Session.create(title="main")
        coder_sess = Session.create(
            title=f"{main_sess.id}_subagent_coder", main_session_id=main_sess.id
        )
        assistant = _assistant_message(main_sess.id, "unused")
        deps = _build_agent_services(session=main_sess, assistant=assistant)
        deps["session_service"].list_by_main_session.return_value = [coder_sess]
        deps["bus"].get_status.side_effect = lambda sid: (
            AgentStatus.QUEUED if sid == coder_sess.id else AgentStatus.IDLE
        )
        agent = _make_agent(main_sess.id, deps)

        await agent.handle_cancel()

        runtime = deps["bus"]
        runtime.cancel.assert_awaited_once()
        sent = runtime.cancel.await_args
        self.assertIsInstance(sent.args[0], CancelMessage)
        self.assertEqual(coder_sess.id, sent.args[0].session_id)

    async def test_handle_cancel_skips_non_running_children(self) -> None:
        """只有 RUNNING 子代理才收级联；idle 的跳过（无在途可取消）。"""

        main_sess = Session.create(title="main")
        idle_sess = Session.create(
            title=f"{main_sess.id}_subagent_coder", main_session_id=main_sess.id
        )
        assistant = _assistant_message(main_sess.id, "unused")
        deps = _build_agent_services(session=main_sess, assistant=assistant)
        deps["session_service"].list_by_main_session.return_value = [idle_sess]
        deps["bus"].get_status.return_value = AgentStatus.IDLE
        agent = _make_agent(main_sess.id, deps)

        await agent.handle_cancel()

        deps["bus"].cancel.assert_not_awaited()

    async def test_handle_cancel_is_noop_when_idle(self) -> None:
        """无在途轮次时 cancel 安全：不抛错、不发级联，状态归位 IDLE。"""

        session = Session.create(title="main")
        assistant = _assistant_message(session.id, "unused")
        deps = _build_agent_services(session=session, assistant=assistant)
        deps["session_service"].list_by_main_session.return_value = []
        agent = _make_agent(session.id, deps)

        await agent.handle_cancel()

        deps["bus"].cancel.assert_not_awaited()
        self.assertEqual(AgentStatus.IDLE, agent.status)

    async def test_subagent_cancel_is_swallowed_to_keep_runtime_alive(self) -> None:
        """子代理被取消时吞掉 CancelledError：handler 正常返回 None，绝不逃逸毒化 runtime。"""

        session = Session.create(
            title="main_subagent_coder", main_session_id="main", allowed_tools=("bash",)
        )
        assistant = _assistant_message(session.id, "unused")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=5.0
        )
        deps["session_service"].list_by_main_session.return_value = []
        agent = _make_agent(session.id, deps)
        request = AgentMessage(
            content="task",
            sender=MAIN_AGENT_NAME,
            recipient="coder",
            session_id=session.id,
        )
        run = asyncio.create_task(agent.handle_message(request))
        while agent._drive_task is None:
            await asyncio.sleep(0.01)

        await agent.handle_cancel()

        outcome = await run  # 必须正常返回、而非 CancelledError
        self.assertIsNone(outcome)
        self.assertEqual(AgentStatus.IDLE, agent.status)


class RuntimeManagerEndToEndTests(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._managers: list[AgentRuntimeManager] = []

    async def asyncTearDown(self) -> None:
        for manager in self._managers:
            if manager.is_running:
                await manager.stop()

    def _manager(
        self,
        deps: dict[str, Any],
        *,
        bus: AsyncMessageBus | None = None,
    ) -> AgentRuntimeManager:
        manager_deps = {k: v for k, v in deps.items() if k != "bus"}
        manager = AgentRuntimeManager(
            **manager_deps,
            bus=bus or AsyncMessageBus(),
        )
        self._managers.append(manager)
        return manager

    async def test_main_agent_round_trip_through_local_runtime(self) -> None:
        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "final answer")
        deps = _build_agent_services(session=main_session, assistant=assistant)
        manager = self._manager(deps)
        reply = await manager.send_message(
            AgentMessage(
                content="hello",
                sender="user",
                session_id=main_session.id,
            )
        )

        assert isinstance(reply, Answered)
        self.assertEqual("final answer", reply.message.content)

    async def test_rpc_into_running_session_returns_queued(self) -> None:
        """第二发 ask 穿过真实 runtime 必须原样拿到 Queued，不被边界包成别的东西。"""

        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "final answer")
        deps = _build_agent_services(
            session=main_session, assistant=assistant, graph_delay=0.2
        )
        manager = self._manager(deps)

        first = asyncio.create_task(
            manager.send_message(
                AgentMessage(
                    content="first",
                    sender="user",
                    session_id=main_session.id,
                )
            )
        )
        await asyncio.sleep(0.05)
        self.assertEqual(1, deps["message_service"].add.await_count)

        outcome = await manager.send_message(
            AgentMessage(
                content="second",
                sender="user",
                session_id=main_session.id,
            )
        )

        # 被排队的那一发仍然入库，并且第一轮照常收尾。
        self.assertEqual(Queued(session_id=main_session.id), outcome)
        self.assertEqual(2, deps["message_service"].add.await_count)
        first_outcome = await first
        assert isinstance(first_outcome, Answered)
        self.assertEqual("final answer", first_outcome.message.content)

    async def test_dispatch_drives_subagent_session_end_to_end(self) -> None:
        main_session = Session.create(title="main")
        coder_session = Session.create(
            title=f"{main_session.id}_subagent_coder", main_session_id=main_session.id
        )
        assistant = _assistant_message(coder_session.id, "done")
        deps = _build_agent_services(
            session=coder_session, assistant=assistant, sent_to_main=True
        )
        session_service = deps["session_service"]
        session_service.get.side_effect = lambda session_id: (
            coder_session if session_id == coder_session.id else main_session
        )
        session_service.list_by_main_session.return_value = [coder_session]
        bus = AsyncMessageBus()
        manager = self._manager(deps, bus=bus)

        await bus.dispatch(
            AgentMessage(
                content="write quicksort",
                sender=MAIN_AGENT_NAME,
                recipient="coder",
                session_id=main_session.id,
            )
        )
        await manager.stop()
        deps["message_service"].add.assert_awaited_once()
        deps["graph"].ainvoke.assert_awaited_once()

    async def test_dispatch_unknown_subagent_raises_value_error(self) -> None:
        main_session = Session.create(title="main")
        coder_session = Session.create(
            title=f"{main_session.id}_subagent_coder", main_session_id=main_session.id
        )
        assistant = _assistant_message(coder_session.id, "unused")
        deps = _build_agent_services(session=coder_session, assistant=assistant)
        deps["session_service"].get.return_value = main_session
        deps["session_service"].list_by_main_session.return_value = [coder_session]

        bus = AsyncMessageBus()
        self._manager(deps, bus=bus)

        with self.assertRaises(ValueError) as raised:
            await bus.dispatch(
                AgentMessage(
                    content="hi",
                    sender=MAIN_AGENT_NAME,
                    recipient="researcher",
                    session_id=main_session.id,
                )
            )
        self.assertIn("coder", str(raised.exception))

    async def test_agent_message_rejects_empty_session_id(self) -> None:
        with self.assertRaises(DomainValidationError):
            AgentMessage(content="hi", sender="user", session_id="  ")

    async def test_cancel_interrupts_inflight_rpc_and_runtime_survives(self) -> None:
        """端到端：cancel 打断在途 ask，调用方拿到 CancelledError，且 runtime 不被毒化。"""

        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "long-running")
        deps = _build_agent_services(
            session=main_session, assistant=assistant, graph_delay=5.0
        )
        bus = AsyncMessageBus()
        manager = self._manager(deps, bus=bus)

        ask = asyncio.create_task(
            manager.send_message(
                AgentMessage(content="go", sender="user", session_id=main_session.id)
            )
        )
        # 等主控真正进入 RUNNING 并 parked 在 drive 子 task 上。
        while bus.get_status(main_session.id) != AgentStatus.RUNNING:
            await asyncio.sleep(0.01)

        await manager.cancel(CancelMessage(session_id=main_session.id, sender="cli"))

        with self.assertRaises(asyncio.CancelledError):
            await ask
        self.assertEqual(AgentStatus.IDLE, bus.get_status(main_session.id))

        # 未被毒化：把 graph 换成秒回并让历史出现新回复，再跑一轮应正常产出 Answered。
        async def _fast(**_kwargs: Any) -> dict[str, Any]:
            deps["session_service"].history.return_value = [
                assistant,
                _assistant_message(main_session.id, "second ok"),
            ]
            return {
                "turns": 1,
                "sent_to_main": False,
            }

        deps["graph"].ainvoke.side_effect = _fast
        reply = await manager.send_message(
            AgentMessage(content="again", sender="user", session_id=main_session.id)
        )
        assert isinstance(reply, Answered)
        self.assertEqual("second ok", reply.message.content)
        await manager.stop()

    async def test_running_subagent_drains_pending_inbound_messages_before_idle(self) -> None:
        """运行中的子代理在当前轮结束后，会自动重新驱动以消费积压的消息。"""
        session = Session.create(
            title="main-session_subagent_worker",
            main_session_id="main-session",
        )
        assistant = _assistant_message(session.id, "done")
        deps = _build_agent_services(
            session=session, assistant=assistant, graph_delay=0.05
        )
        agent = _make_agent(session.id, deps)

        first = asyncio.create_task(
            agent.handle_message(
                AgentMessage(
                    content="first task",
                    sender=MAIN_AGENT_NAME,
                    recipient="worker",
                    session_id=session.id,
                ),
            )
        )
        await asyncio.sleep(0.01)
        self.assertEqual(AgentStatus.RUNNING, agent.status)

        # 此时投递第二条消息，由于正在 RUNNING，排队并返回 None
        second_result = await agent.handle_message(
            AgentMessage(
                content="second task",
                sender=MAIN_AGENT_NAME,
                recipient="worker",
                session_id=session.id,
            ),
        )
        self.assertIsNone(second_result)

        # 等待第一轮（及其内部排队触发的第二轮）全部执行完毕
        await first
        self.assertEqual(AgentStatus.IDLE, agent.status)
        # graph 应当被连续驱动 2 次以消化排队消息
        self.assertEqual(2, deps["graph"].ainvoke.call_count)

    async def test_single_subscription_receives_user_turn_and_later_background_wakeup(self) -> None:
        """一次注册能收到用户提问输出，也能收到第一轮结束后后台唤醒的第二轮输出，且 run_id 独立。"""
        from agent.core.domain.streaming import (
            RunCompleted,
            RunStarted,
            StreamEvent,
            TextDelta,
        )

        main_session = Session.create(title="main")
        first_answer = _assistant_message(main_session.id, "first reply")
        second_answer = _assistant_message(main_session.id, "second reply")
        deps = _build_agent_services(session=main_session, assistant=first_answer)
        answers = [first_answer, second_answer]
        deps["session_service"].history = AsyncMock(side_effect=lambda _sid: [answers.pop(0)])

        second_done = asyncio.Event()
        turn_index = 0

        async def _astream(**kwargs: Any) -> dict[str, Any]:
            nonlocal turn_index
            turn_index += 1
            on_event = kwargs["on_event"]
            if turn_index == 1:
                on_event(TextDelta(content="hello "))
                on_event(TextDelta(content="first"))
            else:
                on_event(TextDelta(content="from background"))
                second_done.set()
            return {"turns": 1, "sent_to_main": False}

        deps["graph"].astream.side_effect = _astream
        manager = self._manager(deps)
        service = AgentService(runtime=manager)

        received: list[StreamEvent] = []
        second_ended = asyncio.Event()

        def _on_event(ev: StreamEvent) -> None:
            received.append(ev)
            if isinstance(ev.payload, RunCompleted) and second_done.is_set():
                second_ended.set()

        unsubscribe = deps["stream_hub"].subscribe(main_session.id, _on_event)
        try:
            outcome = await service.ask(
                session_id=main_session.id, question="hi", sender="user"
            )
            assert isinstance(outcome, Answered)
            self.assertEqual("first reply", outcome.message.content)
            # 第一轮结束不注销监听。
            self.assertTrue(deps["stream_hub"].has_subscribers(main_session.id))

            # 模拟第一轮完全结束后，子代理回报或后台任务完成唤醒主控。
            await manager._bus.dispatch(
                AgentMessage(
                    content="[background task 'build' finished: exit=0]",
                    sender="background_task",
                    session_id=main_session.id,
                )
            )
            await asyncio.wait_for(second_ended.wait(), timeout=2.0)
        finally:
            unsubscribe()

        first_run_events = [e for e in received if e.run_id == received[0].run_id]
        second_run_events = [e for e in received if e.run_id != received[0].run_id]
        self.assertTrue(first_run_events)
        self.assertTrue(second_run_events)
        self.assertEqual(
            [
                RunStarted(),
                TextDelta(content="hello "),
                TextDelta(content="first"),
                RunCompleted(message=first_answer),
            ],
            [e.payload for e in first_run_events],
        )
        self.assertEqual(
            [
                RunStarted(),
                TextDelta(content="from background"),
                RunCompleted(message=second_answer),
            ],
            [e.payload for e in second_run_events],
        )

    async def test_unsubscribe_mid_run_does_not_cancel_execution(self) -> None:
        """停止监听不等于取消运行：退订后本轮继续完成并正常返回 Answered。"""
        from agent.core.domain.streaming import RunStarted, StreamEvent, TextDelta

        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "completed in background")
        deps = _build_agent_services(session=main_session, assistant=assistant)
        first_chunk_sent = asyncio.Event()
        proceed = asyncio.Event()

        async def _astream(**kwargs: Any) -> dict[str, Any]:
            on_event = kwargs["on_event"]
            on_event(TextDelta(content="part1"))
            first_chunk_sent.set()
            await proceed.wait()
            on_event(TextDelta(content="part2"))
            return {"turns": 1, "sent_to_main": False}

        deps["graph"].astream.side_effect = _astream
        manager = self._manager(deps)
        service = AgentService(runtime=manager)

        received: list[StreamEvent] = []
        unsubscribe = deps["stream_hub"].subscribe(main_session.id, received.append)

        ask_task = asyncio.create_task(
            service.ask(session_id=main_session.id, question="go", sender="user")
        )
        await asyncio.wait_for(first_chunk_sent.wait(), timeout=2.0)
        unsubscribe()
        proceed.set()

        outcome = await asyncio.wait_for(ask_task, timeout=2.0)
        assert isinstance(outcome, Answered)
        self.assertEqual("completed in background", outcome.message.content)
        self.assertEqual(
            [RunStarted(), TextDelta(content="part1")],
            [e.payload for e in received],
        )

    async def test_stream_error_publishes_error_event_and_keeps_subscription(self) -> None:
        from agent.core.domain.streaming import RunError, RunStarted, StreamEvent, TextDelta

        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "unused")
        deps = _build_agent_services(session=main_session, assistant=assistant)

        async def _failing_astream(**kwargs: Any) -> dict[str, Any]:
            kwargs["on_event"](TextDelta(content="partial"))
            raise RuntimeError("stream boom")

        deps["graph"].astream.side_effect = _failing_astream
        manager = self._manager(deps)
        service = AgentService(runtime=manager)

        received: list[StreamEvent] = []
        unsubscribe = deps["stream_hub"].subscribe(main_session.id, received.append)
        try:
            with self.assertRaises(AgentInternalError):
                await service.ask(
                    session_id=main_session.id, question="boom", sender="user"
                )
            self.assertEqual(
                [RunStarted(), TextDelta(content="partial")],
                [e.payload for e in received[:-1]],
            )
            self.assertIsInstance(received[-1].payload, RunError)
            assert isinstance(received[-1].payload, RunError)
            self.assertIn("stream boom", received[-1].payload.message)
            self.assertTrue(deps["stream_hub"].has_subscribers(main_session.id))
        finally:
            unsubscribe()

    async def test_explicit_cancel_publishes_cancelled_event_and_resets_idle(self) -> None:
        from agent.core.domain.streaming import RunCancelled, RunStarted, StreamEvent

        main_session = Session.create(title="main")
        assistant = _assistant_message(main_session.id, "unused")
        deps = _build_agent_services(session=main_session, assistant=assistant)
        started = asyncio.Event()

        async def _slow_astream(**_kwargs: Any) -> dict[str, Any]:
            started.set()
            await asyncio.Event().wait()
            return {"turns": 1, "sent_to_main": False}

        deps["graph"].astream.side_effect = _slow_astream
        bus = AsyncMessageBus()
        manager = self._manager(deps, bus=bus)
        service = AgentService(runtime=manager)

        received: list[StreamEvent] = []
        unsubscribe = deps["stream_hub"].subscribe(main_session.id, received.append)
        try:
            run = asyncio.create_task(
                service.ask(session_id=main_session.id, question="go", sender="user")
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await service.cancel(session_id=main_session.id, sender="cli")

            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, timeout=2.0)

            self.assertEqual(
                [RunStarted(), RunCancelled()],
                [e.payload for e in received],
            )
            self.assertEqual(AgentStatus.IDLE, bus.get_status(main_session.id))
            self.assertTrue(deps["stream_hub"].has_subscribers(main_session.id))
        finally:
            unsubscribe()
        self.assertFalse(deps["stream_hub"].has_subscribers(main_session.id))


class AsyncMessageBusTests(IsolatedAsyncioTestCase):
    async def test_unregistered_bus_fails_loudly(self) -> None:
        bus = AsyncMessageBus()
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            await bus.dispatch(
                AgentMessage(sender="user", content="hi", session_id="s1")
            )
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            await bus.cancel(CancelMessage(sender="user", session_id="s1"))

    async def test_stop_drains_cascaded_tasks(self) -> None:
        bus = AsyncMessageBus()
        events: list[str] = []

        async def _on_dispatch(msg: AgentMessage):
            async def _run() -> None:
                events.append(f"start:{msg.content}")
                if msg.content == "first":
                    await bus.dispatch(
                        AgentMessage(sender="coder", content="second", session_id=msg.session_id)
                    )
                await asyncio.sleep(0.02)
                events.append(f"done:{msg.content}")

            return _run()

        def _on_cancel(msg: CancelMessage):
            async def _run() -> None:
                events.append(f"cancel:{msg.session_id}")

            return _run()

        bus.register_handlers(on_dispatch=_on_dispatch, on_cancel=_on_cancel)
        await bus.dispatch(AgentMessage(sender="user", content="first", session_id="s1"))
        await bus.cancel(CancelMessage(sender="user", session_id="s1"))
        await bus.stop()

        self.assertIn("done:first", events)
        self.assertIn("done:second", events)
        self.assertIn("cancel:s1", events)


