"""真 SQLite 下的单表 ``suspensions`` 仓储与 ``list_after_seq`` 水位查询集成测试。"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from uuid import uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.exceptions import DomainValidationError
from agent.core.domain.interruption import (
    AskUserRequest,
    PermissionRequest,
    SuspendedItem,
    Suspension,
    SuspensionStatus,
)
from agent.core.domain.messages import MessageKind
from agent.core.domain.model_messages import ModelMessage, ToolCall
from agent.core.infrastructure.db import (
    SqlAlchemyUnitOfWorkRunner,
    build_database_engine,
    initialize_database,
)
from agent.core.infrastructure.settings import DatabaseSettings


class SqliteSuspensionRepositoryTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._db_url = f"sqlite+aiosqlite:///{Path(self._dir.name) / 'agentdesk.db'}"
        self.engine = build_database_engine(DatabaseSettings(database_url=self._db_url))
        await initialize_database(self.engine)
        self._factory = async_sessionmaker(self.engine, expire_on_commit=False)
        self._runner = SqlAlchemyUnitOfWorkRunner(self._factory)
        self._sessions = SessionService(uow_runner=self._runner)
        self._messages = MessageService(
            uow_runner=self._runner,
            session_service=self._sessions,
        )

    async def asyncTearDown(self) -> None:
        await self.engine.dispose()

    def _build_suspension(
        self,
        *,
        session_id: str,
        notify_session_id: str | None = None,
        anchor_seq: int = 2,
        turns: int = 2,
        sent_to_main: bool = False,
    ) -> Suspension:
        notify = notify_session_id or session_id
        c2 = ToolCall(
            id="call-2",
            name="edit_file",
            arguments={"path": "/etc/hosts", "old_text": "a", "new_text": "b"},
        )
        c3 = ToolCall(
            id="call-3",
            name="ask_user",
            arguments={"question": "Proceed?", "options": ["yes", "no"]},
        )
        item1 = SuspendedItem(
            call=c2,
            request=PermissionRequest(
                interruption_id=str(uuid4()),
                session_id=notify,
                tool_call_id="call-2",
                name="edit_file",
                arguments=dict(c2.arguments),
                allow_always=True,
            ),
        )
        item2 = SuspendedItem(
            call=c3,
            request=AskUserRequest(
                interruption_id=str(uuid4()),
                session_id=notify,
                question="Proceed?",
                options=("yes", "no"),
                recommended="yes",
            ),
        )
        return Suspension(
            id=str(uuid4()),
            session_id=session_id,
            notify_session_id=notify,
            status=SuspensionStatus.SUSPENDED,
            anchor_seq=anchor_seq,
            turns=turns,
            scratch={"hook_flag": True},
            sent_to_main=sent_to_main,
            pending_items=(item1, item2),
        )

    async def test_roundtrip_and_build_resolutions(self) -> None:
        session = await self._sessions.create(title="main")
        original = self._build_suspension(
            session_id=session.id,
            anchor_seq=5,
            turns=3,
            sent_to_main=True,
        )

        await self._runner.run(lambda uow: uow.suspensions.save(original))

        restarted_engine = build_database_engine(DatabaseSettings(database_url=self._db_url))
        try:
            restarted_runner = SqlAlchemyUnitOfWorkRunner(
                async_sessionmaker(restarted_engine, expire_on_commit=False)
            )
            loaded = await restarted_runner.run(lambda uow: uow.suspensions.get(original.id))
        finally:
            await restarted_engine.dispose()

        assert loaded is not None
        self.assertEqual(original.id, loaded.id)
        self.assertEqual(SuspensionStatus.SUSPENDED, loaded.status)
        self.assertEqual(5, loaded.anchor_seq)
        self.assertEqual(3, loaded.turns)
        self.assertEqual({"hook_flag": True}, loaded.scratch)
        self.assertTrue(loaded.sent_to_main)
        self.assertEqual(2, len(loaded.pending_items))
        self.assertEqual("call-2", loaded.pending_items[0].call.id)
        self.assertEqual("edit_file", loaded.pending_items[0].call.name)

        requests = loaded.requests
        self.assertIsInstance(requests[0], PermissionRequest)
        self.assertIsInstance(requests[1], AskUserRequest)

        resolutions = loaded.build_resolutions(
            {
                "call-2": {"decision": "always"},
                loaded.pending_items[1].id: {"answer": "yes"},
            }
        )
        self.assertEqual("allow_always", resolutions["call-2"]["decision"])
        self.assertEqual("yes", resolutions["call-3"]["answer"])

        with self.assertRaises(DomainValidationError):
            loaded.build_resolutions(
                {"call-2": {"decision": "forever"}, "call-3": {"answer": "y"}}
            )
        with self.assertRaises(DomainValidationError):
            loaded.build_resolutions({"call-2": {"decision": "allow"}})

    async def test_partial_unique_index_and_concurrent_consume_cas(self) -> None:
        session = await self._sessions.create(title="single-active")
        first = self._build_suspension(session_id=session.id)
        second = self._build_suspension(session_id=session.id)

        await self._runner.run(lambda uow: uow.suspensions.save(first))
        with self.assertRaises(IntegrityError):
            await self._runner.run(lambda uow: uow.suspensions.save(second))

        claims = await asyncio.gather(
            *(
                self._runner.run(lambda uow: uow.suspensions.consume(first.id))
                for _ in range(5)
            )
        )
        self.assertEqual(1, sum(1 for ok in claims if ok))

        saved_second = await self._runner.run(lambda uow: uow.suspensions.save(second))
        self.assertEqual(second.id, saved_second.id)

    async def test_notify_session_aggregation_cancel_and_cascade_delete(self) -> None:
        main = await self._sessions.create(title="main-agg")
        sub = await self._sessions.create(
            title=f"{main.id}_subagent_coder",
            main_session_id=main.id,
        )
        main_sus = self._build_suspension(session_id=main.id, notify_session_id=main.id)
        sub_sus = self._build_suspension(session_id=sub.id, notify_session_id=main.id)

        await self._runner.run(lambda uow: uow.suspensions.save(main_sus))
        await self._runner.run(lambda uow: uow.suspensions.save(sub_sus))

        active = await self._runner.run(
            lambda uow: uow.suspensions.list_active_by_notify_session(main.id)
        )
        self.assertEqual({main.id, sub.id}, {item.session_id for item in active})

        cancelled = await self._runner.run(
            lambda uow: uow.suspensions.cancel_for_session(main.id)
        )
        self.assertEqual(1, cancelled)

        await self._sessions.delete(sub.id)
        self.assertIsNone(
            await self._runner.run(lambda uow: uow.suspensions.get(sub_sus.id))
        )

    async def test_message_list_after_seq_returns_strictly_newer_messages(self) -> None:
        session = await self._sessions.create(title="watermark")
        m1 = await self._messages.add(
            session_id=session.id,
            message=ModelMessage.human("first"),
            metadata={"kind": MessageKind.USER, "source": "user"},
        )
        m2 = await self._messages.add(
            session_id=session.id,
            message=ModelMessage.human("subagent report", name="coder"),
            metadata={"kind": MessageKind.USER, "source": "agent"},
        )
        after = await self._runner.run(
            lambda uow: uow.messages.list_after_seq(session.id, after_seq=m1.seq)
        )
        self.assertEqual([m2.id], [item.id for item in after])
        self.assertEqual("agent", after[0].metadata["source"])
