"""Unit tests for the minimal non-fullscreen AgentDesk CLI."""

from __future__ import annotations

import io
import threading
from collections.abc import Callable
from typing import Any
from unittest import TestCase
from uuid import uuid4

from rich.console import Console

from tui.app import AgentDeskApp


class _FakeClient:
    """In-memory AgentClientPort double for deterministic CLI tests."""

    def __init__(self) -> None:
        self.sessions: list[dict[str, Any]] = [
            {
                "id": "sess-1",
                "title": "Existing Session",
                "user_id": "u1",
                "parent_session_id": None,
                "main_session_id": None,
                "allowed_tools": [],
                "parent_last_seq": None,
                "created_at": "2026-11-14T10:00:00+00:00",
                "updated_at": "2026-11-14T10:00:00+00:00",
            }
        ]
        self.messages: dict[str, list[dict[str, Any]]] = {"sess-1": []}
        self.models = [
            {"id": "gpt-5", "name": "GPT-5"},
            {"id": "claude-sonnet", "name": "Claude Sonnet"},
        ]
        self.current_model = self.models[0]
        self.checked_out: set[str] = set()
        self.permission_replies: list[tuple[str, str]] = []
        self.ask_user_replies: list[tuple[str, str]] = []
        self.permission_replied = threading.Event()
        self.ask_user_replied = threading.Event()
        self.cancelled: list[str] = []
        self.ask_handler: Callable[[_FakeClient, str, str], dict[str, Any]] | None = None
        self.resume_handler: (
            Callable[[_FakeClient, str, dict[str, dict[str, Any]]], dict[str, Any]] | None
        ) = None
        self.resume_calls: list[tuple[str, dict[str, dict[str, Any]]]] = []
        self.suspensions_by_session: dict[str, list[dict[str, Any]]] = {}
        self._listeners: dict[str, dict[object, Callable[[dict[str, Any]], None]]] = {}
        self._listeners_lock = threading.Lock()
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def checkout(self, session_id: str) -> None:
        self.checked_out.add(session_id)

    def release(self, session_id: str) -> None:
        self.checked_out.discard(session_id)

    def health(self, *, timeout: float | None = None) -> dict[str, Any]:
        del timeout
        return {"status": "ok"}

    def list_sessions(self, *, timeout: float | None = None) -> list[dict[str, Any]]:
        del timeout
        return list(self.sessions)

    def get_session(self, session_id: str) -> dict[str, Any]:
        for s in self.sessions:
            if s["id"] == session_id:
                return s
        raise KeyError(session_id)

    def create_session(
        self, title: str | None = None, allowed_tools: list[str] | None = None
    ) -> dict[str, Any]:
        sid = f"sess-{len(self.sessions) + 1}"
        sess = {
            "id": sid,
            "title": title or "New Chat",
            "user_id": "u1",
            "parent_session_id": None,
            "main_session_id": None,
            "allowed_tools": list(allowed_tools or []),
            "parent_last_seq": None,
            "created_at": "2026-11-14T10:00:00+00:00",
            "updated_at": "2026-11-14T10:00:00+00:00",
        }
        self.sessions.insert(0, sess)
        self.messages[sid] = []
        return sess

    def rename_session(self, session_id: str, title: str) -> dict[str, Any]:
        s = self.get_session(session_id)
        s["title"] = title
        return s

    def resume_session(
        self,
        session_id: str,
        title: str | None = None,
        parent_last_seq: int | None = None,
    ) -> dict[str, Any]:
        del title, parent_last_seq
        return self.create_session(title=f"Fork of {session_id}")

    def delete_session(self, session_id: str) -> None:
        self.sessions = [s for s in self.sessions if s["id"] != session_id]

    def compact_session(self, session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "status": "compacted",
            "kind": "summary",
            "estimated_tokens_before": 12_000,
            "estimated_tokens_after": 3_200,
            "message": "",
        }

    def list_messages(
        self, session_id: str, *, timeout: float | None = None
    ) -> list[dict[str, Any]]:
        del timeout
        return list(self.messages.get(session_id, []))

    def subscribe(
        self,
        session_id: str,
        callback: Callable[[dict[str, Any]], None],
    ) -> Callable[[], None]:
        token = object()
        with self._listeners_lock:
            self._listeners.setdefault(session_id, {})[token] = callback

        def _unsubscribe() -> None:
            with self._listeners_lock:
                bucket = self._listeners.get(session_id)
                if bucket is not None:
                    bucket.pop(token, None)
                    if not bucket:
                        self._listeners.pop(session_id, None)

        return _unsubscribe

    def has_subscribers(self, session_id: str) -> bool:
        with self._listeners_lock:
            return bool(self._listeners.get(session_id))

    def emit(
        self,
        session_id: str,
        event: str,
        data: dict[str, Any],
        *,
        run_id: str | None = None,
    ) -> bool:
        with self._listeners_lock:
            callbacks = tuple(self._listeners.get(session_id, {}).values())
        if not callbacks:
            return False
        payload = {
            "session_id": session_id,
            "run_id": run_id,
            "event": event,
            "data": data,
        }
        for cb in callbacks:
            cb(payload)
        return True

    def ask(self, session_id: str, question: str) -> dict[str, Any]:
        if self.ask_handler is not None:
            return self.ask_handler(self, session_id, question)
        run_id = uuid4().hex
        self.emit(session_id, "run_started", {}, run_id=run_id)
        self.emit(session_id, "text_delta", {"content": f"Echo: {question}"}, run_id=run_id)
        msg = {
            "id": f"m-{run_id[:6]}",
            "session_id": session_id,
            "seq": 2,
            "role": "assistant",
            "content": f"Echo: {question}",
            "tool_calls": [],
            "metadata": {},
        }
        self.emit(session_id, "message_end", {"message": msg}, run_id=run_id)
        return msg

    def cancel(self, session_id: str) -> None:
        self.cancelled.append(session_id)

    def resume(
        self,
        suspend_id: str,
        responses: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        self.resume_calls.append((suspend_id, dict(responses)))
        if self.resume_handler is not None:
            return self.resume_handler(self, suspend_id, responses)
        return {"status": "ok"}

    def list_suspensions(self, session_id: str) -> list[dict[str, Any]]:
        return list(self.suspensions_by_session.get(session_id, []))

    def list_mcps(self) -> list[dict[str, Any]]:
        return [
            {
                "id": "fs",
                "description": "Local filesystem tools",
                "state": "connected",
                "error": None,
                "tool_count": 4,
            },
            {
                "id": "broken",
                "description": "Broken MCP",
                "state": "failed",
                "error": "connection refused",
                "tool_count": 0,
            },
        ]

    def retry_mcp(self, server_id: str) -> dict[str, Any]:
        return {
            "id": server_id,
            "description": "Recovered MCP",
            "state": "connected",
            "error": None,
            "tool_count": 3,
        }

    def list_skills(self) -> list[dict[str, Any]]:
        return [{"name": "brainstorming", "description": "Design helper"}]

    def list_models(self) -> list[dict[str, Any]]:
        return list(self.models)

    def get_current_model(self) -> dict[str, Any]:
        return dict(self.current_model)

    def select_model(self, model_id: str) -> dict[str, Any]:
        for m in self.models:
            if m["id"] == model_id:
                self.current_model = m
                return m
        raise ValueError(model_id)


def _run_cli(
    client: _FakeClient,
    inputs: list[str],
    *,
    session_id: str | None = None,
    continue_last: bool = False,
    initial_model: str | None = None,
) -> tuple[str, AgentDeskApp]:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, no_color=True, width=120)
    it = iter(inputs)

    def _input(_prompt: str) -> str:
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError from exc

    app = AgentDeskApp(
        client=client,
        session_id=session_id,
        continue_last=continue_last,
        initial_model=initial_model,
        console=console,
        input_fn=_input,
    )
    app.run()
    return buf.getvalue(), app


class AgentDeskCliTests(TestCase):
    def test_startup_prints_single_banner_and_closes_cleanly(self) -> None:
        client = _FakeClient()
        output, _ = _run_cli(client, ["/exit"])

        self.assertEqual(1, output.count("AgentDesk"))
        self.assertIn("GPT-5", output)
        self.assertTrue(client.closed)

    def test_turn_streams_text_and_tool_events(self) -> None:
        client = _FakeClient()

        def _handler(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            rid = "run-1"
            c.emit(session_id, "run_started", {}, run_id=rid)
            c.emit(session_id, "text_delta", {"content": "Checking..."}, run_id=rid)
            c.emit(
                session_id,
                "tool_call",
                {"id": "tc-1", "name": "read_file", "arguments": {"path": "foo.py"}},
                run_id=rid,
            )
            c.emit(
                session_id,
                "tool_result",
                {"tool_call_id": "tc-1", "content": '{"ok": true, "result": "content"}'},
                run_id=rid,
            )
            c.emit(session_id, "text_delta", {"content": "Done."}, run_id=rid)
            msg = {
                "id": "m2",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "Done.",
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id=rid)
            return msg

        client.ask_handler = _handler
        output, _ = _run_cli(client, ["check foo.py", "/exit"])

        self.assertIn("Checking...", output)
        self.assertIn("read_file(foo.py)", output)
        self.assertIn("content", output)
        self.assertIn("Done.", output)

    def test_permission_and_ask_user_prompts_resume_sequentially(self) -> None:
        client = _FakeClient()

        def _ask(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            c.emit(session_id, "run_started", {}, run_id="r1")
            return {
                "status": "suspended",
                "session_id": session_id,
                "suspend_id": "sus-1",
                "items": [
                    {
                        "id": "perm-1",
                        "tool_call_id": "call-perm-1",
                        "kind": "permission",
                        "permission_id": "perm-1",
                        "session_id": session_id,
                        "name": "bash",
                        "arguments": {"command": "ls -la"},
                    }
                ],
            }

        def _resume(
            c: _FakeClient,
            suspend_id: str,
            responses: dict[str, dict[str, Any]],
        ) -> dict[str, Any]:
            del responses
            session_id = c.sessions[0]["id"]
            if suspend_id == "sus-1":
                return {
                    "status": "suspended",
                    "session_id": session_id,
                    "suspend_id": "sus-2",
                    "items": [
                        {
                            "id": "ask-1",
                            "tool_call_id": "call-ask-1",
                            "kind": "ask_user",
                            "interruption_id": "ask-1",
                            "session_id": session_id,
                            "question": "Pick style",
                            "options": ["Dark", "Light"],
                            "recommended": "Dark",
                        }
                    ],
                }
            msg = {
                "id": "m-ok",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "All done",
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id="r3")
            return msg

        client.ask_handler = _ask
        client.resume_handler = _resume
        output, _ = _run_cli(client, ["run", "y", "1", "/exit"])

        self.assertEqual(
            [
                ("sus-1", {"call-perm-1": {"decision": "allow"}}),
                ("sus-2", {"call-ask-1": {"answer": "Dark"}}),
            ],
            client.resume_calls,
        )
        self.assertIn("Permission required:", output)
        self.assertIn("Pick style", output)
        self.assertIn("All done", output)

    def test_batch_suspended_items_are_collected_and_resumed_together(self) -> None:
        """同轮多个挂起项按序向用户询问后打包一次 ``resume`` 提交。"""

        client = _FakeClient()

        def _ask(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            c.emit(session_id, "run_started", {}, run_id="run-batch")
            return {
                "status": "suspended",
                "session_id": session_id,
                "suspend_id": "sus-batch",
                "items": [
                    {
                        "id": "perm-c1",
                        "tool_call_id": "c1",
                        "kind": "permission",
                        "permission_id": "perm-c1",
                        "session_id": session_id,
                        "name": "execute_mcp",
                        "arguments": {"mcp": "github", "tool": "list_issues", "arguments": {}},
                    },
                    {
                        "id": "ask-c2",
                        "tool_call_id": "c2",
                        "kind": "ask_user",
                        "interruption_id": "ask-c2",
                        "session_id": session_id,
                        "question": "Continue?",
                        "options": ["Yes", "No"],
                    },
                ],
            }

        def _resume(
            c: _FakeClient,
            suspend_id: str,
            responses: dict[str, dict[str, Any]],
        ) -> dict[str, Any]:
            del suspend_id, responses
            session_id = c.sessions[0]["id"]
            msg = {
                "id": "m-ok",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "Both handled",
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id="run-batch-2")
            return msg

        client.ask_handler = _ask
        client.resume_handler = _resume
        output, _ = _run_cli(client, ["run", "1", "2", "/exit"])

        self.assertEqual(
            [
                (
                    "sus-batch",
                    {"c1": {"decision": "allow"}, "c2": {"answer": "No"}},
                )
            ],
            client.resume_calls,
        )
        self.assertIn("Permission required:", output)
        self.assertIn("Continue?", output)
        self.assertIn("Both handled", output)

    def test_permission_always_allow_only_when_allowed_by_policy(self) -> None:
        client = _FakeClient()

        def _ask(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            c.emit(session_id, "run_started", {}, run_id="run-perm-tiers")
            return {
                "status": "suspended",
                "session_id": session_id,
                "suspend_id": "sus-tiers",
                "items": [
                    {
                        "id": "perm-expand",
                        "tool_call_id": "c-exp",
                        "kind": "permission",
                        "permission_id": "perm-expand",
                        "session_id": session_id,
                        "name": "bash",
                        "arguments": {
                            "command": "uv sync",
                            "sandbox": "expanded",
                            "justification": "Need network to install deps",
                        },
                        "allow_always": True,
                    },
                    {
                        "id": "perm-escape",
                        "tool_call_id": "c-esc",
                        "kind": "permission",
                        "permission_id": "perm-escape",
                        "session_id": session_id,
                        "name": "bash",
                        "arguments": {
                            "command": "docker ps",
                            "sandbox": "unsandboxed",
                            "justification": "Talk to host docker daemon",
                        },
                        "allow_always": False,
                    },
                ],
            }

        def _resume(
            c: _FakeClient,
            suspend_id: str,
            responses: dict[str, dict[str, Any]],
        ) -> dict[str, Any]:
            del suspend_id, responses
            session_id = c.sessions[0]["id"]
            msg = {
                "id": "m-tiers",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "Done",
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id="run-perm-tiers-2")
            return msg

        client.ask_handler = _ask
        client.resume_handler = _resume
        output, _ = _run_cli(client, ["go", "2", "2", "/exit"])

        self.assertEqual(
            [
                (
                    "sus-tiers",
                    {
                        "c-exp": {"decision": "allow_always"},
                        "c-esc": {"decision": "reject"},
                    },
                )
            ],
            client.resume_calls,
        )
        self.assertIn("[SANDBOX]", output)
        self.assertIn("[UNSANDBOXED]", output)
        self.assertIn("Need network to install deps", output)
        self.assertIn("Talk to host docker daemon", output)

    def test_background_wakeup_after_turn_prints_to_console(self) -> None:
        client = _FakeClient()
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, no_color=True, width=120)
        step = 0

        def _input(_prompt: str) -> str:
            nonlocal step
            step += 1
            if step == 1:
                return "start build"
            if step == 2:
                self.assertTrue(client.has_subscribers("sess-1"))
                client.emit("sess-1", "run_started", {}, run_id="bg-2")
                client.emit("sess-1", "text_delta", {"content": "Build succeeded!"}, run_id="bg-2")
                client.emit(
                    "sess-1",
                    "message_end",
                    {
                        "message": {
                            "id": "m-bg-2",
                            "session_id": "sess-1",
                            "seq": 4,
                            "role": "assistant",
                            "content": "Build succeeded!",
                            "tool_calls": [],
                            "metadata": {},
                        }
                    },
                    run_id="bg-2",
                )
                return "/exit"
            raise EOFError

        app = AgentDeskApp(client=client, session_id="sess-1", console=console, input_fn=_input)
        app.run()

        output = buf.getvalue()
        self.assertIn("Echo: start build", output)
        self.assertIn("Build succeeded!", output)

    def test_resume_switches_subscription_and_renders_history(self) -> None:
        client = _FakeClient()
        client.sessions.append(
            {
                "id": "sess-b",
                "title": "Session B",
                "user_id": "u1",
                "parent_session_id": None,
                "main_session_id": None,
                "allowed_tools": [],
                "parent_last_seq": None,
                "created_at": "2026-11-14T10:05:00+00:00",
                "updated_at": "2026-11-14T10:05:00+00:00",
            }
        )
        client.messages["sess-b"] = [
            {
                "id": "m-u1",
                "session_id": "sess-b",
                "seq": 1,
                "role": "human",
                "content": "hi from history",
                "tool_calls": [],
                "metadata": {},
            },
            {
                "id": "m-a1",
                "session_id": "sess-b",
                "seq": 2,
                "role": "assistant",
                "content": "hello back",
                "tool_calls": [],
                "metadata": {},
            },
        ]

        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, no_color=True, width=120)
        commands = iter(["/resume sess-b", "/exit"])

        def _input(_prompt: str) -> str:
            cmd = next(commands)
            if cmd == "/exit":
                self.assertFalse(client.has_subscribers("sess-1"))
                self.assertTrue(client.has_subscribers("sess-b"))
                self.assertEqual([], client.cancelled)
                # 切走后旧会话的迟到事件不会渲染出来
                client.emit("sess-1", "text_delta", {"content": "LEAK FROM A"}, run_id="r-a")
            return cmd

        app = AgentDeskApp(client=client, session_id="sess-1", console=console, input_fn=_input)
        app.run()

        output = buf.getvalue()
        self.assertIn("hi from history", output)
        self.assertIn("hello back", output)
        self.assertNotIn("LEAK FROM A", output)

    def test_slash_commands_model_mcp_skills_and_help(self) -> None:
        client = _FakeClient()
        output, app = _run_cli(
            client,
            [
                "/help",
                "/model",
                "/model claude-sonnet",
                "/mcp",
                "/mcp retry broken",
                "/skills",
                "/exit",
            ],
        )

        self.assertEqual("claude-sonnet", app.model_id)
        self.assertIn("Claude Sonnet", output)
        self.assertIn("connection refused", output)
        self.assertIn("MCP broken: connected (3 tools)", output)
        self.assertIn("[connected]", output)
        self.assertIn("[failed]", output)
        self.assertIn("brainstorming", output)
        self.assertIn("/compact", output)
        self.assertIn("/last [n]", output)

    def test_mcp_tool_summary_error_preview_last_and_render(self) -> None:
        client = _FakeClient()

        def _handler(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            rid = "run-mcp"
            c.emit(session_id, "run_started", {}, run_id=rid)
            c.emit(
                session_id,
                "tool_call",
                {
                    "id": "tc-sql-1",
                    "name": "execute_mcp",
                    "arguments": {
                        "mcp": "text2sql",
                        "tool": "execute_readonly_sql",
                        "arguments": {"sql": "DELETE FROM orders"},
                    },
                },
                run_id=rid,
            )
            c.emit(
                session_id,
                "tool_result",
                {
                    "tool_call_id": "tc-sql-1",
                    "content": (
                        '{"ok": false, "error": {"code": "sql_denied", '
                        '"message": "Only SELECT statements are allowed"}}'
                    ),
                },
                run_id=rid,
            )
            c.emit(
                session_id,
                "tool_call",
                {
                    "id": "tc-sql-2",
                    "name": "execute_mcp",
                    "arguments": {
                        "mcp": "text2sql",
                        "tool": "execute_readonly_sql",
                        "arguments": {"sql": "SELECT region, SUM(amount) FROM orders GROUP BY 1"},
                    },
                },
                run_id=rid,
            )
            c.emit(
                session_id,
                "tool_result",
                {
                    "tool_call_id": "tc-sql-2",
                    "content": (
                        '{"ok": true, "columns": ["region", "revenue"], '
                        '"rows": [["East", 1200], ["West", 980]], "row_count": 2}'
                    ),
                },
                run_id=rid,
            )
            reply = "| region | revenue |\n| --- | --- |\n| East | 1200 |"
            c.emit(session_id, "text_delta", {"content": reply}, run_id=rid)
            msg = {
                "id": "m-sql",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": reply,
                "tool_calls": [],
                "metadata": {"usage": {"input_tokens": 500, "output_tokens": 80}},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id=rid)
            return msg

        client.ask_handler = _handler
        output, _ = _run_cli(
            client,
            ["revenue by region", "/last list", "/last 1", "/last 2", "/render", "/exit"],
        )

        self.assertIn("mcp:text2sql.execute_readonly_sql(DELETE FROM orders)", output)
        self.assertIn("Error [sql_denied]: Only SELECT statements are allowed", output)
        self.assertIn("2 rows (region, revenue)", output)
        self.assertIn("500 in / 80 out", output)
        self.assertIn("Tool #1:", output)
        self.assertIn("Tool #2:", output)
        self.assertIn("FAILED", output)
        self.assertIn("East", output)

    def test_compact_token_delta_and_delete_confirmation(self) -> None:
        client = _FakeClient()
        output, app = _run_cli(
            client,
            ["/compact", "/delete", "n", "/delete", "y", "/exit"],
            session_id="sess-1",
        )

        self.assertIn("12,000 -> 3,200 tokens", output)
        self.assertIn("Cancelled.", output)
        self.assertIn("Session deleted.", output)
        self.assertIsNone(app.current_session)
        self.assertEqual([], client.sessions)

    def test_continue_last_and_initial_model_and_oneshot(self) -> None:
        client = _FakeClient()
        client.messages["sess-1"] = [
            {
                "id": "m1",
                "session_id": "sess-1",
                "seq": 1,
                "role": "human",
                "content": "previous turn",
                "tool_calls": [],
                "metadata": {},
            }
        ]
        output, app = _run_cli(
            client,
            ["/session", "/exit"],
            continue_last=True,
            initial_model="claude-sonnet",
        )

        self.assertEqual("claude-sonnet", app.model_id)
        self.assertIn("previous turn", output)
        self.assertIn("Existing Session", output)

        # One-shot mode: no interactive banner, returns 0 on success
        buf = io.StringIO()
        oneshot_client = _FakeClient()
        oneshot_app = AgentDeskApp(
            client=oneshot_client,
            console=Console(file=buf, force_terminal=False, no_color=True, width=120),
        )
        rc = oneshot_app.run_once("quick question")
        self.assertEqual(0, rc)
        self.assertIn("Echo: quick question", buf.getvalue())
        self.assertNotIn("AgentDesk v", buf.getvalue())
        self.assertTrue(oneshot_client.closed)

    def test_permission_displays_full_long_command_and_ask_user_reprompts_blank(self) -> None:
        client = _FakeClient()
        long_cmd = "echo " + "x" * 100 + " --tail-sentinel"

        def _ask(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            c.emit(session_id, "run_started", {}, run_id="run-long")
            return {
                "status": "suspended",
                "session_id": session_id,
                "suspend_id": "sus-long",
                "items": [
                    {
                        "id": "perm-long",
                        "tool_call_id": "call-long",
                        "kind": "permission",
                        "permission_id": "perm-long",
                        "session_id": session_id,
                        "name": "bash",
                        "arguments": {"command": long_cmd},
                    },
                    {
                        "id": "ask-norec",
                        "tool_call_id": "call-ask",
                        "kind": "ask_user",
                        "interruption_id": "ask-norec",
                        "session_id": session_id,
                        "question": "Which quarter?",
                        "options": ["Q1", "Q2"],
                    },
                ],
            }

        def _resume(
            c: _FakeClient,
            suspend_id: str,
            responses: dict[str, dict[str, Any]],
        ) -> dict[str, Any]:
            del suspend_id, responses
            session_id = c.sessions[0]["id"]
            msg = {
                "id": "m-long",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "OK",
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id="run-long-2")
            return msg

        client.ask_handler = _ask
        client.resume_handler = _resume
        # "" triggers blank reprompt before "2" selects Q2
        output, _ = _run_cli(client, ["go", "1", "", "2", "/exit"])

        self.assertIn("--tail-sentinel", output)
        self.assertIn("Please enter an answer", output)
        self.assertEqual(
            [
                (
                    "sus-long",
                    {"call-long": {"decision": "allow"}, "call-ask": {"answer": "Q2"}},
                )
            ],
            client.resume_calls,
        )

    def test_slash_command_completer_and_cli_parser(self) -> None:
        from prompt_toolkit.document import Document

        from tui.__main__ import build_parser
        from tui.helpers import SLASH_COMMANDS
        from tui.input_prompt import SlashCommandCompleter

        completer = SlashCommandCompleter(
            SLASH_COMMANDS,
            get_models=lambda: [("gpt-5", "GPT-5"), ("claude-sonnet", "Claude")],
            get_mcps=lambda: [("text2sql", "connected"), ("broken", "failed")],
            get_sessions=lambda: [("sess-1", "Sales Analysis")],
        )

        cmds = [c.text for c in completer.get_completions(Document("/re"), None)]
        self.assertIn("/resume", cmds)
        self.assertIn("/render", cmds)

        models = [c.text for c in completer.get_completions(Document("/model cl"), None)]
        self.assertEqual(["claude-sonnet"], models)

        mcp_sub = [c.text for c in completer.get_completions(Document("/mcp r"), None)]
        self.assertEqual(["retry "], mcp_sub)

        mcp_ids = [c.text for c in completer.get_completions(Document("/mcp retry br"), None)]
        self.assertEqual(["broken"], mcp_ids)

        sessions = [c.text for c in completer.get_completions(Document("/resume se"), None)]
        self.assertEqual(["sess-1"], sessions)

        args = build_parser().parse_args(["-c", "-m", "gpt-5", "-p", "hello"])
        self.assertTrue(args.continue_last)
        self.assertEqual("gpt-5", args.model)
        self.assertEqual("hello", args.prompt)

    def test_bare_exit_and_quit_leave_repl_without_calling_model(self) -> None:
        for cmd in ("exit", "EXIT", "quit"):
            with self.subTest(cmd=cmd):
                client = _FakeClient()
                called = False

                def _fail_ask(*_args: object, **_kwargs: object) -> dict[str, Any]:
                    nonlocal called
                    called = True
                    return {}

                client.ask_handler = _fail_ask
                _run_cli(client, [cmd])
                self.assertFalse(called)

    def test_silence_background_loggers_blocks_stderr_tracebacks_and_supports_log_file(
        self,
    ) -> None:
        import contextlib
        import io
        import logging
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from tui.helpers import silence_background_loggers

        stderr = io.StringIO()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AGENTDESK_LOG_FILE", None)
            silence_background_loggers()
            with contextlib.redirect_stderr(stderr):
                try:
                    raise RuntimeError("model 404")
                except RuntimeError:
                    logging.getLogger("agent.core.infrastructure.model.chat_model").exception(
                        "Async LLM invoke failed"
                    )
        self.assertEqual("", stderr.getvalue())

        with TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "logs" / "agentdesk.log"
            stderr_file_mode = io.StringIO()
            with patch.dict(os.environ, {"AGENTDESK_LOG_FILE": str(log_file)}, clear=False):
                silence_background_loggers()
                with contextlib.redirect_stderr(stderr_file_mode):
                    logging.getLogger("agent.core.infrastructure.runtime.routed_agent").error(
                        "routed failure"
                    )
            # 恢复静音模式，避免残留文件句柄影响后续测试。
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("AGENTDESK_LOG_FILE", None)
                silence_background_loggers()

            self.assertEqual("", stderr_file_mode.getvalue())
            content = log_file.read_text(encoding="utf-8")
            self.assertIn("routed failure", content)

    def test_split_completed_markdown_keeps_fenced_code_blocks_intact(self) -> None:
        from tui.helpers import split_completed_markdown

        # 普通段落遇空行即切分
        committed, tail = split_completed_markdown("Hello **world**\n\nNext")
        self.assertEqual("Hello **world**\n\n", committed)
        self.assertEqual("Next", tail)

        # 未闭合围栏代码块内部的空行绝不切分
        open_code = "```bash\necho 1\n\necho 2\n"
        self.assertEqual(("", open_code), split_completed_markdown(open_code))

        # 闭合围栏代码块后遇空行整块切出
        closed_code = "```bash\necho 1\n\necho 2\n```\n\nAfter"
        committed2, tail2 = split_completed_markdown(closed_code)
        self.assertEqual("```bash\necho 1\n\necho 2\n```\n\n", committed2)
        self.assertEqual("After", tail2)

    def test_terminal_streaming_renders_markdown_instead_of_raw_syntax(self) -> None:
        """真实终端模式（is_terminal=True）流式输出自动渲染 Markdown，不裸露 ** 星号。"""
        from io import StringIO

        from rich.console import Console

        client = _FakeClient()

        def _handler(c: _FakeClient, session_id: str, question: str) -> dict[str, Any]:
            del question
            rid = "run-md"
            c.emit(session_id, "run_started", {}, run_id=rid)
            chunks = [
                "**Title** — intro\n\n",
                "```python\nprint(1)\n```\n\n",
                "Tail **bold**",
            ]
            for chunk in chunks:
                c.emit(session_id, "text_delta", {"content": chunk}, run_id=rid)
            msg = {
                "id": "m-md",
                "session_id": session_id,
                "seq": 2,
                "role": "assistant",
                "content": "".join(chunks),
                "tool_calls": [],
                "metadata": {},
            }
            c.emit(session_id, "message_end", {"message": msg}, run_id=rid)
            return msg

        client.ask_handler = _handler
        buf = StringIO()
        console = Console(file=buf, force_terminal=True, width=80, color_system="standard")
        it = iter(["hi", "exit"])
        app = AgentDeskApp(client=client, console=console, input_fn=lambda _p="": next(it))
        app.run()

        rendered = buf.getvalue()
        self.assertIn("Title", rendered)
        self.assertIn("print", rendered)
        self.assertIn("Tail", rendered)
        self.assertNotIn("**Title**", rendered)
        self.assertNotIn("**bold**", rendered)
