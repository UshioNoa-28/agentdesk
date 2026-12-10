"""AgentDesk 非全屏终端 CLI（保留原生滚屏、复制、多行输入与命令补全）。"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rich.console import Console, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.status import Status

from tui import __version__
from tui.helpers import (
    SLASH_COMMANDS,
    format_duration,
    format_timestamp,
    format_tool_detail_text,
    format_tool_result_preview,
    format_tool_summary,
    get_clean_cwd,
    is_tool_result_error,
    split_completed_markdown,
)
from tui.input_prompt import PromptInput, is_interactive_tty
from tui.local_client import LocalApiClient
from tui.ports import AgentClientPort

_MAX_RECENT_TOOLS = 20


@dataclass
class _ToolRecord:
    """单次工具调用的完整记录，供 ``/last`` 展开查看。"""

    call_id: str
    name: str
    arguments: dict[str, Any]
    result: str = ""
    is_error: bool = False


def _enable_readline() -> None:
    try:
        import readline  # noqa: F401
    except ImportError:
        pass


class AgentDeskApp:
    """实用非全屏终端 REPL：通过 ``AgentClientPort`` 驱动进程内后端。"""

    def __init__(
        self,
        *,
        client: AgentClientPort | None = None,
        session_id: str | None = None,
        continue_last: bool = False,
        initial_model: str | None = None,
        console: Console | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        self.client: AgentClientPort = client if client is not None else LocalApiClient()
        self._initial_session_id = session_id
        self._continue_last = continue_last
        self._initial_model = initial_model
        self.console: Console = console if console is not None else Console()
        self._custom_input = input_fn is not None
        self._input_fn: Callable[[str], str] = input_fn if input_fn is not None else input
        self._prompt_input: PromptInput | None = None

        self.current_session: dict[str, Any] | None = None
        self._pending_title: str | None = None
        self.model_id: str = ""
        self.model_name: str = "default"

        self._cached_models: list[tuple[str, str]] = []
        self._cached_mcps: list[tuple[str, str]] = []
        self._cached_sessions: list[tuple[str, str]] = []

        self._lock = threading.Lock()
        self._print_lock = threading.Lock()
        self._status: Status | None = None
        self._md_live: Live | None = None
        self._md_buffer: str = ""
        self._unsubscribe: Callable[[], None] | None = None
        self._subscribed_session_id: str | None = None

        self._in_turn = False
        self._turn_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._pending_suspensions: queue.Queue[dict[str, Any]] = queue.Queue()
        self._streamed_text = False
        self._line_open = False
        self._turn_started_at: float | None = None
        self._turn_tool_count = 0

        self._recent_tools: deque[_ToolRecord] = deque(maxlen=_MAX_RECENT_TOOLS)
        self._last_assistant_text: str = ""
        self._last_usage: dict[str, Any] = {}

    # -- 主入口与生命周期 -----------------------------------------------

    def run(self) -> None:
        """启动交互式非全屏 REPL，退出时自动释放会话锁与嵌入式运行时。"""

        if not self._custom_input:
            if is_interactive_tty():
                self._prompt_input = PromptInput(
                    commands=SLASH_COMMANDS,
                    get_models=lambda: self._cached_models,
                    get_mcps=lambda: self._cached_mcps,
                    get_sessions=lambda: self._cached_sessions,
                )
            else:
                _enable_readline()

        try:
            self._startup()
            while True:
                self._drain_idle_suspensions()
                try:
                    raw = self._read_main_input("❯ ")
                except EOFError:
                    break
                except KeyboardInterrupt:
                    self._println("[dim]Input cleared. Press Ctrl+D or /exit to quit.[/dim]")
                    continue

                text = raw.strip()
                if not text:
                    continue
                if text.lower() in {"exit", "quit"}:
                    break
                if text.startswith("/"):
                    if self._handle_command(text):
                        break
                    continue
                self._run_turn(text)
        finally:
            self.close()

    def run_once(self, prompt: str) -> int:
        """非交互单轮执行（用于 ``agentdesk -p``），成功返回 0、失败返回 1。"""

        text = prompt.strip()
        if not text:
            self._println("[red]Prompt cannot be empty.[/red]")
            return 1
        try:
            ok = self._startup(quiet_banner=True)
            if not ok:
                return 1
            return 0 if self._run_turn(text) else 1
        finally:
            self.close()

    def close(self) -> None:
        self._stop_status()
        self._unsubscribe_now()
        if self.current_session and self.current_session.get("id"):
            try:
                self.client.release(self.current_session["id"])
            except Exception:
                pass
        try:
            self.client.close()
        except Exception:
            pass

    def _startup(self, *, quiet_banner: bool = False) -> bool:
        healthy = True
        try:
            self.client.health(timeout=20.0)
            if self._initial_model:
                chosen = self.client.select_model(self._initial_model)
                self.model_id = str(chosen.get("id") or self._initial_model)
                self.model_name = str(chosen.get("name") or self.model_id)
            else:
                cur = self.client.get_current_model()
                self.model_id = str(cur.get("id") or "")
                self.model_name = str(cur.get("name") or self.model_id or "default")
        except Exception as exc:  # noqa: BLE001
            healthy = False
            self._println(f"[red]Startup warning: {escape(str(exc))}[/red]")

        mcps, skills = self._refresh_caches()

        if not quiet_banner:
            summary_parts = [
                f"[bold]AgentDesk[/bold] v{__version__}",
                f"[cyan]{escape(self.model_name)}[/cyan]",
            ]
            if mcps:
                connected = sum(1 for m in mcps if m.get("state") == "connected")
                summary_parts.append(f"[dim]MCP {connected}/{len(mcps)}[/dim]")
            if skills:
                summary_parts.append(f"[dim]{len(skills)} skills[/dim]")
            summary_parts.append(f"[dim]{escape(get_clean_cwd())}[/dim]")
            self._println(" · ".join(summary_parts))

            for item in mcps:
                if item.get("state") == "failed":
                    sid = escape(str(item.get("id") or ""))
                    err = escape(str(item.get("error") or "failed"))
                    self._println(
                        f"[yellow]  MCP warning: {sid} ({err}) — /mcp retry {sid}[/yellow]"
                    )

        if self._initial_session_id:
            try:
                session = self.client.get_session(self._initial_session_id)
                self._open_session(session, render_history=not quiet_banner)
            except Exception as exc:  # noqa: BLE001
                self._println(f"[red]Failed to resume session: {escape(str(exc))}[/red]")
                if quiet_banner:
                    return False
        elif self._continue_last:
            self._resume_latest_session(render_history=not quiet_banner)

        return healthy

    def _refresh_caches(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        mcps: list[dict[str, Any]] = []
        skills: list[dict[str, Any]] = []
        try:
            models = self.client.list_models()
            self._cached_models = [
                (str(m.get("id") or ""), str(m.get("name") or m.get("id") or ""))
                for m in models
                if m.get("id")
            ]
        except Exception:
            pass
        try:
            mcps = self.client.list_mcps()
            self._cached_mcps = [
                (str(m.get("id") or ""), str(m.get("state") or ""))
                for m in mcps
                if m.get("id")
            ]
        except Exception:
            pass
        try:
            skills = self.client.list_skills()
        except Exception:
            pass
        try:
            sessions = self.client.list_sessions()
            main_sessions = [s for s in sessions if not s.get("main_session_id")] or sessions
            self._cached_sessions = [
                (str(s.get("id") or "")[:8], str(s.get("title") or "Untitled"))
                for s in main_sessions[:20]
                if s.get("id")
            ]
        except Exception:
            pass
        return mcps, skills

    def _resume_latest_session(self, *, render_history: bool = True) -> None:
        try:
            sessions = self.client.list_sessions()
        except Exception as exc:  # noqa: BLE001
            self._println(f"[red]Failed to load sessions: {escape(str(exc))}[/red]")
            return
        main_sessions = [s for s in sessions if not s.get("main_session_id")]
        if not main_sessions:
            if render_history:
                self._println("[dim]No previous session to continue; starting fresh.[/dim]")
            return
        try:
            self._open_session(main_sessions[0], render_history=render_history)
        except Exception as exc:  # noqa: BLE001
            self._println(f"[red]Failed to continue session: {escape(str(exc))}[/red]")

    # -- 输入包装 -------------------------------------------------------

    def _read_main_input(self, prompt: str) -> str:
        self._stop_status()
        if self._prompt_input is not None:
            return self._prompt_input.prompt_main(prompt)
        return self._input_fn(prompt)

    def _read_inline_input(self, prompt: str) -> str:
        self._stop_status()
        if self._prompt_input is not None:
            return self._prompt_input.prompt_inline(prompt)
        return self._input_fn(prompt)

    # -- 会话与订阅 -----------------------------------------------------

    def _subscribe_session(self, session_id: str) -> None:
        normalized = session_id.strip()
        if not normalized:
            return
        with self._lock:
            if self._subscribed_session_id == normalized and self._unsubscribe is not None:
                return
            old_unsub = self._unsubscribe
            self._unsubscribe = None
            self._subscribed_session_id = None
        if old_unsub is not None:
            try:
                old_unsub()
            except Exception:
                pass

        unsub = self.client.subscribe(normalized, self._on_stream_event)
        with self._lock:
            self._unsubscribe = unsub
            self._subscribed_session_id = normalized

    def _unsubscribe_now(self) -> None:
        with self._lock:
            unsub = self._unsubscribe
            self._unsubscribe = None
            self._subscribed_session_id = None
        if unsub is not None:
            try:
                unsub()
            except Exception:
                pass

    def _ensure_session(self, first_message: str) -> str:
        if self.current_session and self.current_session.get("id"):
            sid = str(self.current_session["id"])
            self._subscribe_session(sid)
            return sid
        title = self._pending_title
        if not title:
            clean = " ".join(first_message.split())
            title = clean[:32] + ("…" if len(clean) > 32 else "")
        session = self.client.create_session(title=title or "New Chat")
        sid = str(session["id"])
        self.client.checkout(sid)
        self.current_session = session
        self._pending_title = None
        self._cached_sessions.insert(0, (sid[:8], str(session.get("title") or "Untitled")))
        self._subscribe_session(sid)
        return sid

    def _open_session(self, session: dict[str, Any], *, render_history: bool = True) -> None:
        old_id = self.current_session.get("id") if self.current_session else None
        new_id = str(session["id"])
        if old_id and old_id != new_id:
            self._unsubscribe_now()
            try:
                self.client.release(old_id)
            except Exception:
                pass
        self.client.checkout(new_id)
        messages = self.client.list_messages(new_id) if render_history else []
        self.current_session = session
        self._pending_title = None
        self._recent_tools.clear()
        self._last_assistant_text = ""
        self._last_usage = {}
        self._subscribe_session(new_id)
        if render_history:
            self._println(
                f"[dim]Session: {escape(str(session.get('title') or 'Untitled'))} "
                f"({new_id[:8]})[/dim]"
            )
            self._render_history(messages)
        try:
            pending = self.client.list_suspensions(new_id)
        except Exception:  # noqa: BLE001
            pending = []
        for entry in pending:
            self._pending_suspensions.put(
                {"session_id": new_id, "event": "run_suspended", "data": entry}
            )

    def _render_history(self, messages: list[dict[str, Any]]) -> None:
        tool_results: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                tool_results[str(msg["tool_call_id"])] = str(msg.get("content") or "")

        for msg in messages:
            role = msg.get("role")
            content = str(msg.get("content") or "")
            meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
            if role in ("system", "tool") or meta.get("kind") in (
                "summary",
                "maintenance",
                "system",
            ):
                continue
            if role == "human":
                sender = meta.get("name") or "subagent"
                prefix = f"[{sender}]" if meta.get("source") == "agent" else "❯"
                self._println(f"[bold cyan]{escape(prefix)}[/bold cyan] {escape(content)}")
            elif role == "assistant":
                if content.strip():
                    self._last_assistant_text = content
                    if self.console.is_terminal:
                        self._print_renderable(Markdown(content))
                    else:
                        self._println(content, markup=False)
                for call in msg.get("tool_calls") or []:
                    name = str(call.get("name") or "")
                    args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
                    cid = str(call.get("id") or "")
                    if name:
                        self._println(f"[dim]• {escape(format_tool_summary(name, args))}[/dim]")
                        if cid in tool_results:
                            raw_res = tool_results[cid]
                            self._print_tool_result_line(raw_res)
                            self._recent_tools.append(
                                _ToolRecord(
                                    call_id=cid,
                                    name=name,
                                    arguments=args,
                                    result=raw_res,
                                    is_error=is_tool_result_error(raw_res),
                                )
                            )

    # -- 流式回调与单轮执行 ---------------------------------------------

    def _on_stream_event(self, payload: dict[str, Any]) -> None:
        cur_id = (self.current_session or {}).get("id")
        if not cur_id or payload.get("session_id") != cur_id:
            return
        if self._in_turn:
            self._turn_queue.put(payload)
            return
        name = str(payload.get("event") or "")
        if name in ("permission_request", "ask_user_request"):
            return
        if name == "run_suspended":
            self._pending_suspensions.put(payload)
            self._println("\n[yellow]后台任务需要人工确认，按 Enter 响应。[/yellow]")
            return
        if name == "run_started":
            self._println("")
        self._render_event(payload)

    def _run_turn(self, question: str) -> bool:
        """执行一轮对话；命中挂起时收集答复并循环 ``resume`` 直至完成。"""

        try:
            session_id = self._ensure_session(question)
        except Exception as exc:  # noqa: BLE001
            self._println(f"[red]Session error: {escape(str(exc))}[/red]")
            return False

        self._turn_started_at = time.monotonic()
        self._turn_tool_count = 0
        try:
            ok, outcome = self._drive_call(
                session_id,
                lambda: self.client.ask(session_id, question),
                initial_status="Thinking...",
            )
            while ok and isinstance(outcome, dict) and outcome.get("status") == "suspended":
                suspend_id = str(outcome.get("suspend_id") or "")
                raw_items = outcome.get("items") or []
                responses = self._collect_suspension_responses(session_id, raw_items)
                if responses is None:
                    try:
                        self.client.cancel(session_id)
                    except Exception:
                        pass
                    return False
                ok, outcome = self._drive_call(
                    session_id,
                    lambda sid=suspend_id, resp=responses: self.client.resume(sid, resp),
                    initial_status="Resuming...",
                )
            return ok
        finally:
            self._turn_started_at = None

    def _drive_call(
        self,
        session_id: str,
        call_fn: Callable[[], dict[str, Any]],
        *,
        initial_status: str,
    ) -> tuple[bool, dict[str, Any] | None]:
        """在后台线程执行一次 ``ask`` / ``resume``，主线程实时渲染流式事件。"""

        while not self._turn_queue.empty():
            try:
                self._turn_queue.get_nowait()
            except queue.Empty:
                break

        self._in_turn = True
        self._streamed_text = False
        self._line_open = False
        error_shown = False
        cancelling = False
        succeeded = True
        final_outcome: dict[str, Any] | None = None

        def _worker() -> None:
            try:
                outcome = call_fn()
                self._turn_queue.put({"event": "_call_done", "outcome": outcome, "error": None})
            except Exception as exc:  # noqa: BLE001
                self._turn_queue.put({"event": "_call_done", "outcome": None, "error": str(exc)})

        worker = threading.Thread(target=_worker, name="agent-turn", daemon=True)
        worker.start()
        self._start_status(initial_status)

        try:
            while True:
                try:
                    item = self._turn_queue.get(timeout=0.1)
                except queue.Empty:
                    if not worker.is_alive():
                        break
                    continue
                except KeyboardInterrupt:
                    if not cancelling:
                        cancelling = True
                        succeeded = False
                        self._stop_status()
                        self._finish_open_line()
                        self._println("[yellow]Cancelling...[/yellow]")
                        self._start_status("Cancelling...")
                        try:
                            self.client.cancel(session_id)
                        except Exception:
                            pass
                        continue
                    self._stop_status()
                    self._println("[yellow]Aborted waiting.[/yellow]")
                    succeeded = False
                    break

                name = str(item.get("event") or "")
                if name == "_call_done":
                    self._stop_status()
                    outcome = item.get("outcome")
                    error = item.get("error")
                    if isinstance(outcome, dict):
                        final_outcome = outcome
                        if outcome.get("status") == "queued":
                            self._println("[dim]Message queued on active session.[/dim]")
                    if error:
                        succeeded = False
                        if not error_shown and not cancelling:
                            self._println(f"[red]Error: {escape(str(error))}[/red]")
                    break

                if name in ("permission_request", "ask_user_request", "run_suspended"):
                    # 主轮挂起由 ``outcome`` 直接带回 ``suspend_id`` 与 ``items`` 统一处理。
                    continue
                if name == "error":
                    error_shown = True
                    succeeded = False
                elif name == "cancelled":
                    succeeded = False
                self._render_event(item)
        finally:
            self._flush_markdown_stream()
            self._stop_status()
            self._finish_open_line()
            self._in_turn = False

        return succeeded, final_outcome

    def _render_event(self, payload: dict[str, Any]) -> None:
        name = str(payload.get("event") or "")
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

        if name == "run_started":
            self._flush_markdown_stream()
            self._streamed_text = False
            if self._in_turn:
                self._start_status("Thinking...")
            return

        if name == "text_delta":
            delta = str(data.get("content") or "")
            if not delta:
                return
            with self._print_lock:
                self._stop_status_locked()
                self._streamed_text = True
                if self.console.is_terminal:
                    self._stream_markdown_delta_locked(delta)
                else:
                    self.console.print(
                        delta, end="", markup=False, highlight=False, soft_wrap=True
                    )
                    self._line_open = not delta.endswith("\n")
            return

        if name == "tool_call":
            self._flush_markdown_stream()
            self._stop_status()
            self._finish_open_line()
            call_id = str(data.get("id") or "")
            tname = str(data.get("name") or "tool")
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            summary = format_tool_summary(tname, args)
            self._turn_tool_count += 1
            self._recent_tools.append(_ToolRecord(call_id=call_id, name=tname, arguments=args))
            self._println(f"[dim]• {escape(summary)}[/dim]")
            if self._in_turn:
                self._start_status(f"Running {summary}...")
            return

        if name == "tool_result":
            self._stop_status()
            call_id = str(data.get("tool_call_id") or "")
            content = str(data.get("content") or "")
            self._record_tool_result(call_id, content)
            self._print_tool_result_line(content, max_len=120)
            if self._in_turn:
                self._start_status("Thinking...")
            return

        if name == "message_end":
            self._flush_markdown_stream()
            self._stop_status()
            msg = data.get("message") if isinstance(data.get("message"), dict) else {}
            content = str(msg.get("content") or "")
            if content.strip():
                self._last_assistant_text = content
            if not self._streamed_text and content.strip():
                if self.console.is_terminal:
                    self._print_renderable(Markdown(content))
                else:
                    self._println(content, markup=False)
            else:
                self._finish_open_line()
            meta = msg.get("metadata") if isinstance(msg.get("metadata"), dict) else {}
            usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
            if usage:
                self._last_usage = dict(usage)
            self._print_turn_footer(usage)
            self._streamed_text = False
            return

        if name == "cancelled":
            self._flush_markdown_stream()
            self._stop_status()
            self._finish_open_line()
            self._println("[yellow]Request interrupted.[/yellow]")
            return

        if name == "error":
            self._flush_markdown_stream()
            self._stop_status()
            self._finish_open_line()
            msg = str(data.get("message") or "Execution failed")
            self._println(f"[red]Error: {escape(msg)}[/red]")

    def _record_tool_result(self, call_id: str, content: str) -> None:
        is_err = is_tool_result_error(content)
        for rec in reversed(self._recent_tools):
            if call_id and rec.call_id == call_id:
                rec.result = content
                rec.is_error = is_err
                return
        if self._recent_tools and not self._recent_tools[-1].result:
            self._recent_tools[-1].result = content
            self._recent_tools[-1].is_error = is_err

    def _print_tool_result_line(self, content: str, *, max_len: int = 120) -> None:
        preview = format_tool_result_preview(content, max_len=max_len)
        if not preview:
            return
        if is_tool_result_error(content):
            self._println(f"[red]  └─ ✗ {escape(preview)}[/red]")
        else:
            self._println(f"[dim]  └─ {escape(preview)}[/dim]")

    def _print_turn_footer(self, usage: dict[str, Any]) -> None:
        parts: list[str] = []
        if self._turn_started_at is not None:
            parts.append(format_duration(time.monotonic() - self._turn_started_at))
        if self._turn_tool_count > 0:
            unit = "tool" if self._turn_tool_count == 1 else "tools"
            parts.append(f"{self._turn_tool_count} {unit}")
        if usage:
            parts.append(
                f"{usage.get('input_tokens', 0):,} in / {usage.get('output_tokens', 0):,} out"
            )
        if parts:
            self._println(f"[dim]─ {' · '.join(parts)}[/dim]")

    # -- 人机挂起交互（终端内联提示） -----------------------------------

    def _drain_idle_suspensions(self) -> None:
        while not self._pending_suspensions.empty():
            try:
                entry = self._pending_suspensions.get_nowait()
            except queue.Empty:
                break
            sid = str(entry.get("session_id") or (self.current_session or {}).get("id") or "")
            data = entry.get("data") if isinstance(entry.get("data"), dict) else {}
            suspend_id = str(data.get("suspend_id") or "")
            items = data.get("items") if isinstance(data.get("items"), list) else []
            if not suspend_id or not items:
                continue
            responses = self._collect_suspension_responses(sid, items)
            if responses is None:
                if sid:
                    try:
                        self.client.cancel(sid)
                    except Exception:
                        pass
                continue
            self._turn_started_at = time.monotonic()
            self._turn_tool_count = 0
            try:
                ok, outcome = self._drive_call(
                    sid,
                    lambda s_id=suspend_id, resp=responses: self.client.resume(s_id, resp),
                    initial_status="Resuming...",
                )
                while ok and isinstance(outcome, dict) and outcome.get("status") == "suspended":
                    next_id = str(outcome.get("suspend_id") or "")
                    next_items = outcome.get("items") or []
                    next_resp = self._collect_suspension_responses(sid, next_items)
                    if next_resp is None:
                        if sid:
                            try:
                                self.client.cancel(sid)
                            except Exception:
                                pass
                        break
                    ok, outcome = self._drive_call(
                        sid,
                        lambda s_id=next_id, resp=next_resp: self.client.resume(s_id, resp),
                        initial_status="Resuming...",
                    )
            finally:
                self._turn_started_at = None

    def _collect_suspension_responses(
        self,
        session_id: str,
        items: list[dict[str, Any]],
    ) -> dict[str, dict[str, Any]] | None:
        """按序提示本批挂起项并收集答复映射；用户取消返回 ``None``。"""

        del session_id
        responses: dict[str, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            key = str(
                item.get("tool_call_id")
                or item.get("id")
                or item.get("permission_id")
                or item.get("interruption_id")
                or ""
            )
            if not key:
                continue
            kind = str(item.get("kind") or "")
            if kind == "permission" or "permission_id" in item:
                decision = self._prompt_permission(item)
                responses[key] = {"decision": decision}
            else:
                answer = self._prompt_ask_user(item)
                if answer is None:
                    return None
                responses[key] = {"answer": answer}
        return responses

    def _prompt_permission(self, data: dict[str, Any]) -> str:
        self._stop_status()
        self._finish_open_line()
        tool_name = str(data.get("name") or "tool")
        args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
        allow_always = bool(data.get("allow_always", False))
        sandbox_mode = str(args.get("sandbox") or "")
        justification = str(args.get("justification") or "").strip()

        badge = (
            "[bold red][UNSANDBOXED][/bold red] "
            if sandbox_mode == "unsandboxed"
            else "[yellow][SANDBOX][/yellow] "
            if sandbox_mode == "expanded"
            else ""
        )
        tool_summary = escape(format_tool_summary(tool_name, args))
        self._println(f"{badge}[yellow]Permission required:[/yellow] {tool_summary}")
        # 审批时展示完整命令/参数，避免被截断后盲目放行。
        if tool_name in ("bash", "run_background") and isinstance(args.get("command"), str):
            cmd_full = args["command"].strip()
            if len(cmd_full) > 80 or "\n" in cmd_full:
                self._println(f"[dim]  command:\n    {escape(cmd_full)}[/dim]")
        elif tool_name == "execute_mcp" and isinstance(args.get("arguments"), dict):
            pretty = json.dumps(args["arguments"], ensure_ascii=False, indent=2)
            self._println(f"[dim]  args: {escape(pretty)}[/dim]")
        if justification:
            self._println(f"[dim]  reason: {escape(justification)}[/dim]")

        prompt = (
            "[1] Allow once  [2] Always allow (settings.json)  [3] Reject [3]: "
            if allow_always
            else "[1] Allow once  [2] Reject [2]: "
        )
        try:
            ans = self._read_inline_input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""

        if allow_always and ans in {"2", "a", "always", "allow_always"}:
            return "allow_always"
        if ans in {"1", "y", "yes", "allow", "once"}:
            return "allow"
        return "reject"

    def _prompt_ask_user(self, data: dict[str, Any]) -> str | None:
        self._stop_status()
        self._finish_open_line()
        question = str(data.get("question") or "")
        options = [str(o) for o in (data.get("options") or [])]
        recommended = data.get("recommended")
        self._println(f"[cyan]Question:[/cyan] {escape(question)}")
        for idx, opt in enumerate(options, 1):
            mark = " [green](recommended)[/green]" if recommended and opt == recommended else ""
            self._println(f"  {idx}. {escape(opt)}{mark}")

        prompt = (
            f"Answer (number/text, Enter for '{recommended}'): "
            if recommended
            else "Answer (number or text): "
        )
        while True:
            try:
                raw = self._read_inline_input(prompt).strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if raw or recommended:
                break
            self._println("[yellow]Please enter an answer (or Ctrl+C to cancel).[/yellow]")

        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if not raw and recommended:
            return str(recommended)
        return raw

    # -- 斜杠命令 -------------------------------------------------------

    def _handle_command(self, raw: str) -> bool:
        """执行斜杠命令；返回 ``True`` 表示退出 REPL。"""

        parts = raw[1:].strip().split(None, 1)
        if not parts:
            return False
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        try:
            return self._dispatch_command(cmd, arg)
        except Exception as exc:  # noqa: BLE001
            self._println(f"[red]Command '/{escape(cmd)}' failed: {escape(str(exc))}[/red]")
            return False

    def _dispatch_command(self, cmd: str, arg: str) -> bool:
        if cmd in ("exit", "quit", "q"):
            return True

        if cmd == "help":
            for name, desc in SLASH_COMMANDS:
                self._println(
                    f"  [bold]{escape(f'{name:<18}')}[/bold] [dim]{escape(desc)}[/dim]"
                )
            self._println(
                "[dim]  Shortcuts: Enter=send · Alt+Enter / Ctrl+J=newline · "
                "Tab=complete · Ctrl+C=cancel · Ctrl+D=exit[/dim]"
            )
            return False

        if cmd == "clear":
            self.console.clear()
            return False

        if cmd == "new":
            old_id = self.current_session.get("id") if self.current_session else None
            self._unsubscribe_now()
            self.current_session = None
            self._pending_title = arg or None
            self._recent_tools.clear()
            self._last_assistant_text = ""
            self._last_usage = {}
            if old_id:
                self.client.release(old_id)
            suffix = f": {escape(arg)}" if arg else ""
            self._println(f"[green]Ready for new session{suffix}.[/green]")
            return False

        if cmd == "sessions":
            self._cmd_sessions(arg)
            return False

        if cmd in ("session", "status"):
            self._cmd_status()
            return False

        if cmd == "resume":
            self._cmd_resume(arg)
            return False

        if cmd == "rename":
            if not self.current_session or not arg:
                self._println("[yellow]Usage: /rename <new_title>[/yellow]")
                return False
            self.current_session = self.client.rename_session(self.current_session["id"], arg)
            self._println(f"[green]Renamed to: {escape(arg)}[/green]")
            return False

        if cmd == "delete":
            self._cmd_delete(arg)
            return False

        if cmd == "compact":
            self._cmd_compact()
            return False

        if cmd in ("last", "tool"):
            self._cmd_last(arg)
            return False

        if cmd in ("render", "md"):
            self._cmd_render()
            return False

        if cmd in ("model", "models"):
            self._cmd_model(arg)
            return False

        if cmd in ("mcp", "mcps"):
            self._cmd_mcp(arg)
            return False

        if cmd == "skills":
            self._cmd_skills()
            return False

        if cmd in ("subagents", "subagent", "sub"):
            self._cmd_subagents()
            return False

        if cmd in ("rewind", "fork"):
            self._cmd_rewind(arg)
            return False

        self._println(f"[yellow]Unknown command '/{escape(cmd)}'. Type /help.[/yellow]")
        return False

    def _cmd_status(self) -> None:
        self._println(
            f"  Model:   [cyan]{escape(self.model_name)}[/cyan] "
            f"[dim]({escape(self.model_id or 'default')})[/dim]"
        )
        if self.current_session:
            s = self.current_session
            self._println(
                f"  Session: {escape(str(s.get('title') or 'Untitled'))} "
                f"[dim]({s.get('id')} · {format_timestamp(s.get('created_at'))})[/dim]"
            )
        else:
            self._println("  Session: [dim](none yet — starts on first message)[/dim]")
        if self._cached_mcps:
            connected = sum(1 for _, state in self._cached_mcps if state == "connected")
            self._println(f"  MCP:     {connected}/{len(self._cached_mcps)} connected")
        if self._last_usage:
            self._println(
                f"  Tokens:  {self._last_usage.get('input_tokens', 0):,} in · "
                f"{self._last_usage.get('output_tokens', 0):,} out · "
                f"{self._last_usage.get('total_tokens', 0):,} total"
            )

    def _cmd_delete(self, arg: str) -> None:
        if not self.current_session:
            self._println("[yellow]No active session yet.[/yellow]")
            return
        sid = str(self.current_session["id"])
        title = str(self.current_session.get("title") or "Untitled")
        force = arg.strip().lower() in {"-f", "--force", "force"}
        if not force:
            try:
                ans = self._read_inline_input(
                    f"Delete session '{title}' ({sid[:8]})? [y/N]: "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                self._println("[dim]Cancelled.[/dim]")
                return
            if ans not in {"y", "yes"}:
                self._println("[dim]Cancelled.[/dim]")
                return
        self._unsubscribe_now()
        self.client.delete_session(sid)
        self.client.release(sid)
        self.current_session = None
        self._recent_tools.clear()
        self._last_assistant_text = ""
        self._last_usage = {}
        self._println("[green]Session deleted.[/green]")

    def _cmd_compact(self) -> None:
        if not self.current_session:
            self._println("[yellow]No active session yet.[/yellow]")
            return
        res = self.client.compact_session(self.current_session["id"])
        status = str(res.get("status") or "compacted")
        kind = str(res.get("kind") or "").strip()
        before = res.get("estimated_tokens_before")
        after = res.get("estimated_tokens_after")
        msg = str(res.get("message") or "").strip()
        detail_parts: list[str] = []
        if kind:
            detail_parts.append(kind)
        if isinstance(before, int) and isinstance(after, int):
            detail_parts.append(f"{before:,} -> {after:,} tokens")
        suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""
        extra = f" · {msg}" if msg else ""
        self._println(f"[green]Context {escape(status)}{escape(suffix)}{escape(extra)}.[/green]")

    def _cmd_last(self, arg: str) -> None:
        if not self._recent_tools:
            self._println("[dim]No tool calls recorded in current session yet.[/dim]")
            return
        records = list(reversed(self._recent_tools))
        if arg.lower() == "list":
            for idx, rec in enumerate(records, 1):
                mark = "[red]✗[/red]" if rec.is_error else "[green]✓[/green]"
                summary = format_tool_summary(rec.name, rec.arguments)
                self._println(f"  {idx}. {mark} {escape(summary)}")
            self._println("[dim]Usage: /last <number> to inspect full output.[/dim]")
            return
        index = 1
        if arg:
            if not arg.isdigit() or not (1 <= int(arg) <= len(records)):
                self._println(
                    f"[yellow]Usage: /last {escape(f'[1-{len(records)} | list]')}[/yellow]"
                )
                return
            index = int(arg)
        rec = records[index - 1]
        status_label = "[red]FAILED[/red]" if rec.is_error else "[green]OK[/green]"
        self._println(
            f"[bold]Tool #{index}:[/bold] {escape(format_tool_summary(rec.name, rec.arguments))} "
            f"\\[{status_label}]"
        )
        if rec.arguments:
            args_text = json.dumps(rec.arguments, ensure_ascii=False, indent=2)
            self._println("[dim]Arguments:[/dim]")
            self._println(args_text, markup=False)
        self._println("[dim]Result:[/dim]")
        self._println(format_tool_detail_text(rec.result), markup=False)

    def _cmd_render(self) -> None:
        if not self._last_assistant_text.strip():
            self._println("[dim]No assistant reply available to render.[/dim]")
            return
        self._print_renderable(Markdown(self._last_assistant_text))

    def _cmd_sessions(self, arg: str) -> None:
        sessions = self.client.list_sessions()
        if not sessions:
            self._println("[dim]No sessions found.[/dim]")
            return
        include_all = arg.strip().lower() == "all"
        shown = sessions if include_all else [s for s in sessions if not s.get("main_session_id")]
        if not shown:
            shown = sessions
        self._cached_sessions = [
            (str(s.get("id") or "")[:8], str(s.get("title") or "Untitled"))
            for s in shown[:20]
            if s.get("id")
        ]
        cur_id = (self.current_session or {}).get("id")
        for idx, s in enumerate(shown[:15], 1):
            mark = "*" if s.get("id") == cur_id else " "
            sub_tag = " [dim]\\[sub][/dim]" if s.get("main_session_id") else ""
            self._println(
                f" {mark} {idx}. {escape(str(s.get('title') or 'Untitled'))}{sub_tag} "
                f"[dim]({str(s.get('id'))[:8]} · {format_timestamp(s.get('updated_at'))})[/dim]"
            )
        self._println("[dim]Use /resume <number|id> to switch.[/dim]")

    def _cmd_resume(self, arg: str) -> None:
        sessions = self.client.list_sessions()
        main_sessions = [s for s in sessions if not s.get("main_session_id")] or sessions
        if not main_sessions:
            self._println("[dim]No sessions found.[/dim]")
            return

        if not arg:
            for idx, s in enumerate(main_sessions[:15], 1):
                self._println(
                    f"  {idx}. {escape(str(s.get('title') or 'Untitled'))} "
                    f"[dim]({str(s.get('id'))[:8]} · {format_timestamp(s.get('updated_at'))})[/dim]"
                )
            try:
                arg = self._read_inline_input("Resume session (number/id): ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if not arg:
                return

        if arg.isdigit() and 1 <= int(arg) <= len(main_sessions):
            target: dict[str, Any] | None = main_sessions[int(arg) - 1]
        else:
            target = next(
                (
                    s
                    for s in sessions
                    if s.get("id") == arg
                    or str(s.get("id", "")).startswith(arg)
                    or (s.get("title") or "").lower() == arg.lower()
                ),
                None,
            )
        if target is None:
            self._println(f"[red]Session not found: {escape(arg)}[/red]")
            return
        self._open_session(target)

    def _cmd_model(self, arg: str) -> None:
        models = self.client.list_models()
        self._cached_models = [
            (str(m.get("id") or ""), str(m.get("name") or m.get("id") or ""))
            for m in models
            if m.get("id")
        ]
        if not models:
            self._println("[yellow]No models configured.[/yellow]")
            return
        if not arg:
            for idx, m in enumerate(models, 1):
                mark = "*" if m.get("id") == self.model_id else " "
                self._println(
                    f" {mark} {idx}. {escape(str(m.get('name') or m.get('id')))} "
                    f"[dim]({escape(str(m.get('id')))})[/dim]"
                )
            self._println("[dim]Usage: /model <number|id>[/dim]")
            return
        if arg.isdigit() and 1 <= int(arg) <= len(models):
            model_id = str(models[int(arg) - 1]["id"])
        else:
            model_id = arg
        chosen = self.client.select_model(model_id)
        self.model_id = str(chosen.get("id") or model_id)
        self.model_name = str(chosen.get("name") or self.model_id)
        self._println(f"[green]Model switched to: {escape(self.model_name)}[/green]")

    def _cmd_mcp(self, arg: str) -> None:
        if arg.startswith("retry "):
            server_id = arg.removeprefix("retry ").strip()
            status = self.client.retry_mcp(server_id)
            sid = escape(str(status.get("id")))
            state = escape(str(status.get("state")))
            count = status.get("tool_count", 0)
            color = "green" if status.get("state") == "connected" else "red"
            self._println(f"[{color}]MCP {sid}: {state} ({count} tools)[/{color}]")
            return
        mcps = self.client.list_mcps()
        self._cached_mcps = [
            (str(m.get("id") or ""), str(m.get("state") or ""))
            for m in mcps
            if m.get("id")
        ]
        if not mcps:
            self._println("[dim]No MCP servers configured.[/dim]")
            return
        for item in mcps:
            state = str(item.get("state") or "")
            color = "green" if state == "connected" else "red" if state == "failed" else "dim"
            err = f" · {item['error']}" if item.get("error") else ""
            desc = str(item.get("description") or "").strip()
            self._println(
                f"  • [bold]{escape(str(item.get('id')))}[/bold] "
                f"[{color}]\\[{escape(state)}][/{color}] "
                f"({item.get('tool_count', 0)} tools){escape(err)}"
            )
            if desc:
                short_desc = desc if len(desc) <= 100 else desc[:99] + "…"
                self._println(f"    [dim]{escape(short_desc)}[/dim]")

    def _cmd_skills(self) -> None:
        skills = self.client.list_skills()
        if not skills:
            self._println("[dim]No skills available.[/dim]")
            return
        for sk in skills:
            self._println(
                f"  • [bold]{escape(str(sk.get('name')))}[/bold] "
                f"[dim]{escape(str(sk.get('description') or ''))}[/dim]"
            )

    def _cmd_subagents(self) -> None:
        all_sessions = self.client.list_sessions()
        cur_id = (self.current_session or {}).get("id")
        subs = [
            s
            for s in all_sessions
            if s.get("main_session_id") and (not cur_id or s.get("main_session_id") == cur_id)
        ]
        if not subs:
            self._println("[dim]No subagent sessions for current session.[/dim]")
            return
        for sub in subs:
            self._println(
                f"  • {escape(str(sub.get('title')))} [dim]({str(sub.get('id'))[:8]})[/dim]"
            )

    def _cmd_rewind(self, arg: str) -> None:
        if not self.current_session:
            self._println("[yellow]No active session to rewind.[/yellow]")
            return
        sid = self.current_session["id"]
        if not arg:
            messages = self.client.list_messages(sid)
            turns = [
                m
                for m in messages
                if m.get("role") == "human"
                and (m.get("metadata") or {}).get("source") != "agent"
            ]
            if not turns:
                self._println("[yellow]No user turns available to rewind.[/yellow]")
                return
            for m in turns:
                preview = " ".join(str(m.get("content") or "").split())[:68]
                self._println(f"  seq {m.get('seq')}: {escape(preview)}")
            self._println("[dim]Usage: /rewind <seq>[/dim]")
            return
        if not arg.isdigit():
            self._println("[yellow]Usage: /rewind <seq>[/yellow]")
            return
        forked = self.client.resume_session(sid, parent_last_seq=max(0, int(arg) - 1))
        self._open_session(forked)

    # -- 输出与状态指示辅助 ---------------------------------------------

    def _start_status(self, message: str) -> None:
        if not self.console.is_terminal:
            return
        with self._print_lock:
            self._flush_md_stream_locked()
            label = f"[dim]{escape(message)}[/dim]"
            if self._status is not None:
                self._status.update(label)
            else:
                self._status = self.console.status(label, spinner="dots")
                self._status.start()

    def _stop_status(self) -> None:
        with self._print_lock:
            self._stop_status_locked()

    def _stop_status_locked(self) -> None:
        if self._status is not None:
            try:
                self._status.stop()
            finally:
                self._status = None

    def _stream_markdown_delta_locked(self, delta: str) -> None:
        """终端流式 Markdown：完整段落永久提交到滚屏历史，未闭合尾部用 transient Live 刷新。"""

        self._md_buffer += delta
        committed, tail = split_completed_markdown(self._md_buffer)
        if committed:
            self._stop_md_live_locked()
            if committed.strip():
                self.console.print(Markdown(committed))
                self.console.print("")
            self._md_buffer = tail

        if self._md_buffer.strip():
            renderable = Markdown(self._md_buffer)
            if self._md_live is None:
                self._md_live = Live(
                    renderable,
                    console=self.console,
                    transient=True,
                    refresh_per_second=12,
                    vertical_overflow="ellipsis",
                )
                self._md_live.start()
            else:
                self._md_live.update(renderable)

    def _flush_markdown_stream(self) -> None:
        with self._print_lock:
            self._flush_md_stream_locked()

    def _flush_md_stream_locked(self) -> None:
        self._stop_md_live_locked()
        if self._md_buffer.strip():
            self.console.print(Markdown(self._md_buffer))
        self._md_buffer = ""

    def _stop_md_live_locked(self) -> None:
        if self._md_live is not None:
            try:
                self._md_live.stop()
            finally:
                self._md_live = None

    def _println(self, text: str, *, markup: bool = True) -> None:
        with self._print_lock:
            self._flush_md_stream_locked()
            self._stop_status_locked()
            self.console.print(text, markup=markup, highlight=False)
            self._line_open = False

    def _print_renderable(self, renderable: RenderableType) -> None:
        with self._print_lock:
            self._flush_md_stream_locked()
            self._stop_status_locked()
            self.console.print(renderable)
            self._line_open = False

    def _finish_open_line(self) -> None:
        with self._print_lock:
            self._flush_md_stream_locked()
            self._stop_status_locked()
            if self._line_open:
                self.console.print("", markup=False)
                self._line_open = False


__all__ = ["AgentDeskApp"]
