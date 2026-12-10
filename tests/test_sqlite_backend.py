"""真 SQLite 后端的集成回归。

覆盖 mock 仓储测不到的两点:``FOR UPDATE`` 在 SQLite 下被编译为空操作
后 seq 仍必须串行,以及连接 PRAGMA(foreign_keys/WAL)确实在每个连接生效。
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from unittest import IsolatedAsyncioTestCase

from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from agent.core.application.services.message_service import MessageService
from agent.core.application.services.session_service import SessionService
from agent.core.domain.entities import Session
from agent.core.domain.model_messages import ModelMessage
from agent.core.infrastructure.db import (
    SqlAlchemyUnitOfWorkRunner,
    build_database_engine,
    initialize_database,
)
from agent.core.infrastructure.settings import DatabaseSettings
from agent.exceptions import SessionNotFoundError


class SqliteBackendIntegrationTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        url = f"sqlite+aiosqlite:///{Path(directory.name) / 'agentdesk.db'}"
        self.engine = build_database_engine(DatabaseSettings(database_url=url))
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

    async def _make_session(self) -> Session:
        return await self._sessions.create(title="race")

    async def _add(self, session_id: str, index: int):
        return await self._messages.add(
            session_id=session_id,
            message=ModelMessage.human(f"concurrent {index}"),
        )

    async def test_concurrent_add_to_same_session_allocates_unique_sequential_seq(
        self,
    ) -> None:
        session = await self._make_session()

        stored = await asyncio.gather(
            *(self._add(session.id, index) for index in range(12))
        )

        seqs = sorted(message.seq for message in stored)
        self.assertEqual(list(range(1, 13)), seqs)

    async def test_fork_seed_starts_from_parent_last_seq(self) -> None:
        session = Session.create(title="forked", parent_last_seq=5)

        async def _insert(uow):
            await uow.sessions.add(session)

        await self._runner.run(_insert)

        msg = await self._add(session.id, 0)
        self.assertEqual(6, msg.seq)

    async def test_add_to_missing_session_raises_not_found(self) -> None:
        with self.assertRaises(SessionNotFoundError):
            await self._add("00000000-0000-0000-0000-000000000000", 0)

    async def test_connection_pragmas_enabled(self) -> None:
        async with self.engine.connect() as conn:
            foreign_keys = (await conn.execute(text("PRAGMA foreign_keys"))).scalar()
            journal_mode = (await conn.execute(text("PRAGMA journal_mode"))).scalar()

        self.assertEqual(1, int(foreign_keys))
        self.assertEqual("wal", str(journal_mode).lower())

    async def test_initialization_preserves_existing_sessions(self) -> None:
        await self._make_session()
        await initialize_database(self.engine)
        async with self.engine.connect() as conn:
            count = (await conn.execute(text("SELECT count(*) FROM sessions"))).scalar()
        self.assertEqual(1, count)


class SqliteEnginePathTests(IsolatedAsyncioTestCase):
    """引擎创建按需补齐缺失的父目录，路径含空格与百分号仍命中同一文件。"""

    async def test_missing_parent_directory_is_created(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "state" / "agentdesk.db"
            engine = build_database_engine(
                DatabaseSettings(database_url=f"sqlite+aiosqlite:///{db_path}")
            )
            self.addCleanup(engine.dispose)
            await initialize_database(engine)
            self.assertTrue(db_path.exists())

    async def test_path_with_space_and_percent_roundtrips_to_same_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "weird dir" / "p%s.db"
            db_path.parent.mkdir(parents=True)
            url = f"sqlite+aiosqlite:///{db_path}"
            settings = DatabaseSettings(database_url=url)
            engine = build_database_engine(settings)
            self.addCleanup(engine.dispose)
            await initialize_database(engine)
            self.assertTrue(db_path.exists())
            self.assertEqual(str(db_path), make_url(settings.database_url).database)

