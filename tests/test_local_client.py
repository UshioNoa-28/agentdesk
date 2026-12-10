"""LocalApiClient 读路径:嵌入式运行时的形状与错误契约。

形状判据来自 HTTP 实现:同名字段、同类型(JSON-safe),UI 层因此
不需要区分传输。流式已实现,终止事件规则由 TurnBridgeRuleTests 直接喂帧演练。
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from tui.local_client import LocalApiClient
from tui.ports import AgentApiError, AgentClientPort


class LocalApiClientTests(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory()
        root = Path(cls._directory.name)
        skill_dir = root / ".agent-desk" / "skills" / "structured-answer"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: structured-answer\n"
            "description: Organize answers into conclusion, evidence, limits.\n"
            "---\n\n"
            "Answer with conclusion first.\n",
            encoding="utf-8",
        )
        (root / ".agent-desk" / "mcp.json").write_text('{"mcpServers": {}}', encoding="utf-8")
        (root / ".agent-desk" / "settings.json").write_text(
            '{"model": {"test-model": {'
            '"name": "Test Model", "base_url": "https://test/v1", "api_key": "test-key", '
            '"context_window": 200000, "max_output_tokens": 4096'
            "}}}",
            encoding="utf-8",
        )
        cls._env = mock.patch.dict(
            os.environ,
            {
                "DATABASE_URL": f"sqlite+aiosqlite:///{root / 'local.db'}",
                "SESSION_LOCK_DIR": str(root / "locks"),
                "WORKSPACE_ROOT": str(root),
            },
        )
        cls._env.start()
        cls.client = LocalApiClient()
        cls.addClassCleanup(cls.client.close)
        cls.addClassCleanup(cls._env.stop)
        cls.addClassCleanup(cls._directory.cleanup)

    # -- 基本形状 ------------------------------------------------------

    def test_lazy_runtime_uses_client_startup_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_db = root / "nested" / "original.db"
            changed_db = root / "changed.db"
            with mock.patch.dict(os.environ, {
                "DATABASE_URL": f"sqlite+aiosqlite:///{original_db}",
                "SESSION_LOCK_DIR": str(root / "locks"),
            }):
                client = LocalApiClient()
            try:
                self.assertIsNone(client._runtime)
                with mock.patch.dict(os.environ, {
                    "DATABASE_URL": f"sqlite+aiosqlite:///{changed_db}",
                    "WORKSPACE_ROOT": str(root / "no-model-config"),
                }):
                    session = client.create_session(title="startup snapshot")
                    self.assertEqual(session["id"], client.get_session(session["id"])["id"])
                self.assertTrue(original_db.exists())
                self.assertFalse(changed_db.exists())
            finally:
                client.close()

    def test_health_matches_http_shape(self) -> None:
        self.assertEqual({"status": "ok"}, self.client.health())

    def test_satisfies_client_port(self) -> None:
        self.assertIsInstance(self.client, AgentClientPort)

    def test_session_crud_roundtrip(self) -> None:
        created = self.client.create_session(title="Local Roundtrip")
        self.assertEqual(
            {
                "id",
                "title",
                "user_id",
                "parent_session_id",
                "main_session_id",
                "allowed_tools",
                "parent_last_seq",
                "created_at",
                "updated_at",
            },
            set(created),
        )
        self.assertEqual("Local Roundtrip", created["title"])
        self.assertIsInstance(created["created_at"], str)
        self.assertIsNone(created["main_session_id"])

        listed = self.client.list_sessions()
        self.assertIn(created["id"], [item["id"] for item in listed])

        fetched = self.client.get_session(created["id"])
        self.assertEqual(created["id"], fetched["id"])

        renamed = self.client.rename_session(created["id"], "Renamed Local")
        self.assertEqual("Renamed Local", renamed["title"])

        # 默认会话不入库 SYSTEM 行：空会话分叉时 parent_last_seq 自然取 0
        forked = self.client.resume_session(created["id"])
        self.assertEqual(created["id"], forked["parent_session_id"])
        self.assertEqual(0, forked["parent_last_seq"])

        self.client.delete_session(forked["id"])
        self.assertNotIn(forked["id"], [item["id"] for item in self.client.list_sessions()])

    def test_list_messages_skips_system_prompt(self) -> None:
        session = self.client.create_session(title="Local History")
        self.assertEqual([], self.client.list_messages(session["id"]))

    def test_compact_returns_dto_envelope(self) -> None:
        session = self.client.create_session(title="Local Compact")
        payload = self.client.compact_session(session["id"])
        self.assertEqual(
            {
                "session_id",
                "status",
                "kind",
                "checkpoint_message_id",
                "estimated_tokens_before",
                "estimated_tokens_after",
                "message",
            },
            set(payload),
        )
        self.assertEqual(session["id"], payload["session_id"])

    def test_management_surfaces(self) -> None:
        mcps = self.client.list_mcps()
        self.assertIsInstance(mcps, list)
        skills = self.client.list_skills()
        names = {item["name"] for item in skills}
        self.assertIn("structured-answer", names)

    # -- 驾驶权签出 ----------------------------------------------------

    def test_checkout_blocks_other_clients_until_released(self) -> None:
        session_id = self.client.create_session(title="Checkout Hold")["id"]
        self.client.checkout(session_id)
        self.client.checkout(session_id)  # 同会话重复签出幂等

        second = LocalApiClient()
        try:
            with self.assertRaises(AgentApiError) as caught:
                second.checkout(session_id)
            self.assertEqual(409, caught.exception.status_code)

            self.client.release(session_id)
            second.checkout(session_id)
            second.release(session_id)
        finally:
            second.close()

    # -- 错误契约 ------------------------------------------------------

    def test_missing_session_maps_to_404(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.get_session("00000000-0000-0000-0000-000000000000")
        self.assertEqual(404, caught.exception.status_code)

    def test_resume_validation_before_dispatch(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.resume("   ", {})
        self.assertEqual(400, caught.exception.status_code)

    def test_unknown_suspend_id_maps_to_404(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.resume("00000000-0000-0000-0000-000000000000", {})
        self.assertEqual(404, caught.exception.status_code)

    def test_list_suspensions_validation_and_empty_default(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.list_suspensions("   ")
        self.assertEqual(400, caught.exception.status_code)
        session = self.client.create_session(title="No Suspensions")
        self.assertEqual([], self.client.list_suspensions(session["id"]))

    def test_cancel_validation(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.cancel("   ")
        self.assertEqual(400, caught.exception.status_code)

    def test_cancel_dispatches_safely(self) -> None:
        self.client.cancel("sess-idle-test")

    def test_subscribe_validation_rejects_empty_session_id(self) -> None:
        with self.assertRaises(AgentApiError) as caught:
            self.client.subscribe("   ", lambda _event: None)
        self.assertEqual(400, caught.exception.status_code)

    def test_subscribe_forwards_stream_hub_events_and_unsubscribes(self) -> None:
        from agent.core.application.ports.runtime.stream import AgentStreamHubPort
        from agent.core.domain.streaming import TextDelta

        received: list[dict] = []
        unsubscribe = self.client.subscribe("sess-sub-test", received.append)

        def _emit(hub: AgentStreamHubPort) -> bool:
            return hub.emit("sess-sub-test", TextDelta(content="ping"), run_id="r-1")

        self.assertTrue(self.client._call(AgentStreamHubPort, _emit))
        self.assertEqual(
            [
                {
                    "session_id": "sess-sub-test",
                    "run_id": "r-1",
                    "event": "text_delta",
                    "data": {"content": "ping"},
                }
            ],
            received,
        )

        unsubscribe()
        self.assertFalse(self.client._call(AgentStreamHubPort, _emit))
        self.assertEqual(1, len(received))
