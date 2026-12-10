"""Shared CLI formatting and logging helpers for AgentDesk."""

from __future__ import annotations

import json
import logging
import os
import re
import warnings
from datetime import datetime
from typing import Any

SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/new [title]", "Start a new session"),
    ("/sessions [all]", "List sessions (add 'all' for subagents)"),
    ("/session", "Show current session and runtime status"),
    ("/resume [id]", "Resume or switch session"),
    ("/rewind [seq]", "Fork before a turn"),
    ("/rename <title>", "Rename current session"),
    ("/delete [-f]", "Delete the current session"),
    ("/compact", "Compact session context"),
    ("/last [n]", "Inspect full arguments and output of recent tool calls"),
    ("/render", "Render the last reply as formatted Markdown"),
    ("/model [id]", "List or switch model"),
    ("/mcp [retry id]", "List or retry MCP servers"),
    ("/skills", "List available skills"),
    ("/subagents", "List subagent sessions"),
    ("/clear", "Clear terminal output"),
    ("/help", "Show available commands"),
    ("/exit", "Exit AgentDesk"),
]

_SILENCED_LOGGERS = (
    "mem0",
    "posthog",
    "openai",
    "langgraph",
    "langchain_openai",
    "langchain_core",
    "langchain",
    "httpx",
    "httpcore",
    "sqlalchemy",
    "mcp",
    "mcp.server",
    "mcp.client",
    "mcp.client.streamable_http",
    "mcp.client.sse",
    "mcp.client.stdio",
)

_APP_LOGGERS = ("agent", "tui")
_LOG_FILE_ENV = "AGENTDESK_LOG_FILE"


def _configure_app_loggers(log_file: str) -> None:
    """把 ``agent`` / ``tui`` 后端日志收口：默认静音，配置 ``AGENTDESK_LOG_FILE`` 时落盘。"""

    handler: logging.Handler
    if log_file:
        path = os.path.expanduser(log_file)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
    else:
        handler = logging.NullHandler()

    for name in _APP_LOGGERS:
        log = logging.getLogger(name)
        for old in list(log.handlers):
            log.removeHandler(old)
            if isinstance(old, logging.FileHandler):
                old.close()
        log.addHandler(handler)
        if log_file:
            log.setLevel(logging.INFO)
        log.propagate = False


def silence_background_loggers() -> None:
    """禁止交互 TUI 期间任何后端/依赖日志经 ``stderr`` 刷屏，按需重定向到文件。"""

    os.environ.setdefault("MEM0_TELEMETRY", "false")
    os.environ.setdefault("LANGCHAIN_OPENAI_TCP_KEEPALIVE", "0")

    # 给无 handler 的 root logger 挂 NullHandler，关闭 Python logging.lastResort 直写 stderr。
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(logging.NullHandler())

    for name in _SILENCED_LOGGERS:
        log = logging.getLogger(name)
        log.handlers.clear()
        log.addHandler(logging.NullHandler())
        log.propagate = False

    _configure_app_loggers(os.environ.get(_LOG_FILE_ENV, "").strip())

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=PendingDeprecationWarning)
    warnings.filterwarnings("ignore", message=".*PostHog.*")
    warnings.filterwarnings("ignore", message=".*http_socket_options.*")


_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def split_completed_markdown(text: str) -> tuple[str, str]:
    """将流式 Markdown 缓冲按“已闭合顶层块”拆分为 ``(committed, tail)``。

    仅在闭合围栏代码块之外遇到空行时切分，确保 ````` 代码块、表格、引用块不会被拦腰截断；
    已完成的块可永久输出到终端滚屏历史，未完成的尾部继续由 ``Live`` 实时刷新。
    """

    fence_char: str | None = None
    fence_len = 0
    has_content = False
    offset = 0
    split_at = 0

    for line in text.splitlines(keepends=True):
        offset += len(line)
        stripped = line.strip()
        if fence_char is None:
            match = _FENCE_OPEN_RE.match(line)
            if match is not None:
                marker = match.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                has_content = True
            elif not stripped:
                if has_content and line.endswith("\n"):
                    split_at = offset
            else:
                has_content = True
        else:
            if (
                stripped
                and all(ch == fence_char for ch in stripped)
                and len(stripped) >= fence_len
            ):
                fence_char = None
                fence_len = 0

    if split_at == 0:
        return "", text
    return text[:split_at], text[split_at:]


def get_clean_cwd() -> str:
    """Get clean current working directory with $HOME replaced by ~."""

    cwd = os.getcwd()
    home = os.path.expanduser("~")
    if cwd.startswith(home):
        return "~" + cwd[len(home) :]
    return cwd


def format_timestamp(ts_str: str | None) -> str:
    """Format ISO timestamp string."""

    if not ts_str:
        return "unknown"
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt.strftime("%b %d %H:%M")
    except Exception:
        return ts_str[:16]


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable label."""

    if seconds < 1.0:
        return f"{int(seconds * 1000)}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    mins, rem = divmod(int(seconds), 60)
    return f"{mins}m {rem}s"


def _clip(text: str, limit: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: max(1, limit - 1)] + "…"


def _preview_arg_dict(arguments: dict[str, Any], limit: int = 72) -> str:
    for key in (
        "sql",
        "query",
        "term",
        "table",
        "path",
        "file_path",
        "pattern",
        "recipient",
        "skill_name",
        "name",
        "mcp",
    ):
        val = arguments.get(key)
        if val is not None and str(val).strip():
            return _clip(str(val), limit)
    pairs = ", ".join(f"{k}={v!r}" for k, v in list(arguments.items())[:2])
    return _clip(pairs, limit)


def format_tool_summary(name: str, arguments: dict[str, Any]) -> str:
    """Format a compact single-line summary for a tool call."""

    if not arguments:
        return name

    if name in ("bash", "run_background") and "command" in arguments:
        return f"{name}({_clip(str(arguments['command']), 80)})"

    if name == "execute_mcp":
        server = str(arguments.get("mcp") or "").strip()
        tool = str(arguments.get("tool") or "").strip()
        inner = arguments.get("arguments")
        target = f"mcp:{server}.{tool}" if server and tool else f"execute_mcp({server or tool})"
        if isinstance(inner, dict) and inner:
            return f"{target}({_preview_arg_dict(inner, 68)})"
        return target

    if name == "list_mcp":
        server = str(arguments.get("mcp") or "").strip()
        query = str(arguments.get("query") or "").strip()
        if server and query:
            return f"list_mcp({server}, query={_clip(query, 48)})"
        if server:
            return f"list_mcp({server})"

    if name == "load_mcp":
        server = str(arguments.get("mcp") or "").strip()
        tools = arguments.get("tools")
        if server and isinstance(tools, list) and tools:
            listed = ", ".join(str(t) for t in tools[:4])
            extra = f" +{len(tools) - 4}" if len(tools) > 4 else ""
            return f"load_mcp({server}: {listed}{extra})"

    if name == "read_file":
        path = str(arguments.get("path") or "").strip()
        pattern = str(arguments.get("pattern") or "").strip()
        start_line = arguments.get("start_line")
        end_line = arguments.get("end_line")
        if path:
            if pattern:
                return f"read_file({_clip(path, 32)}, /{_clip(pattern, 32)}/)"
            if start_line is not None or end_line is not None:
                return f"read_file({_clip(path, 40)}:{start_line or 1}-{end_line or ''})"
            return f"read_file({_clip(path, 56)})"

    if name == "edit_file":
        path = str(arguments.get("path") or "").strip()
        if path:
            return f"edit_file({_clip(path, 56)})"

    if name == "send_message":
        recipient = str(arguments.get("recipient") or "").strip()
        content = str(arguments.get("content") or "").strip()
        if recipient and content:
            return f"send_message(-> {recipient}: {_clip(content, 52)})"

    return f"{name}({_preview_arg_dict(arguments, 72)})"


def _parse_json_envelope(content: str) -> Any:
    raw = content.strip()
    if not raw.startswith(("{", "[")):
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def is_tool_result_error(content: str) -> bool:
    """Return True when a tool result envelope indicates a failure."""

    parsed = _parse_json_envelope(content)
    if not isinstance(parsed, dict):
        return False
    if parsed.get("ok") is False or parsed.get("status") in ("error", "failed"):
        return True
    exit_code = parsed.get("exit_code")
    return isinstance(exit_code, int) and exit_code != 0


def format_tool_result_preview(content: str, max_len: int = 90) -> str:
    """Extract clean, meaningful content from tool results, stripping status/envelope metadata."""

    if not content:
        return ""

    raw = content.strip()
    parsed = _parse_json_envelope(raw)

    result_text = ""
    if isinstance(parsed, dict):
        if "error" in parsed and (
            parsed.get("ok") is False or parsed.get("status") in ("error", "failed")
        ):
            err = parsed["error"]
            if isinstance(err, dict):
                code = str(err.get("code") or "").strip()
                msg = str(err.get("message") or "").strip()
                result_text = f"Error [{code}]: {msg}" if code and msg else f"Error: {msg or code}"
            else:
                result_text = f"Error: {err}"
        elif "exit_code" in parsed and parsed.get("exit_code") not in (0, None):
            code = parsed["exit_code"]
            stderr = str(parsed.get("stderr") or "").strip()
            stdout = str(parsed.get("stdout") or "").strip()
            result_text = f"exit {code}: {stderr or stdout or 'failed'}"
        elif "stdout" in parsed or "stderr" in parsed:
            stdout = str(parsed.get("stdout") or "").strip()
            stderr = str(parsed.get("stderr") or "").strip()
            result_text = stdout or stderr or "(completed)"
        elif "options" in parsed and "question" in parsed:
            opts = parsed.get("options") or []
            q = parsed.get("question") or ""
            result_text = f"Clarification: {q} ({len(opts)} options)"
        elif "rows" in parsed and isinstance(parsed["rows"], list):
            count = parsed.get("row_count", len(parsed["rows"]))
            cols = parsed.get("columns")
            col_hint = (
                f" ({', '.join(str(c) for c in cols[:5])})"
                if isinstance(cols, list) and cols
                else ""
            )
            result_text = f"{count} rows{col_hint}"
        elif any(k in parsed for k in ("result", "data", "summary", "content")):
            for key in ("result", "data", "summary", "content"):
                if key in parsed and parsed[key]:
                    val = parsed[key]
                    result_text = (
                        val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                    )
                    break
        elif "matches" in parsed and isinstance(parsed["matches"], list):
            count = len(parsed["matches"])
            result_text = f"{count} match{'es' if count != 1 else ''} found"
        elif "files" in parsed and isinstance(parsed["files"], list):
            count = len(parsed["files"])
            result_text = f"{count} file{'s' if count != 1 else ''} found"
        elif "tools" in parsed and isinstance(parsed["tools"], list):
            items = [
                x.get("name", str(x)) if isinstance(x, dict) else str(x) for x in parsed["tools"]
            ]
            result_text = ", ".join(items[:4])
            if len(items) > 4:
                result_text += f" (+{len(items) - 4} more)"
        elif "memories" in parsed and isinstance(parsed["memories"], list):
            items = [
                x.get("content", str(x)) if isinstance(x, dict) else str(x)
                for x in parsed["memories"]
            ]
            result_text = "; ".join(items[:2])
        else:
            filtered = {
                k: v
                for k, v in parsed.items()
                if k not in ("ok", "status", "code", "success", "session_id", "caller_session_id")
            }
            if filtered:
                parts = []
                for k, v in filtered.items():
                    if isinstance(v, (str, int, float, bool)):
                        parts.append(str(v))
                    else:
                        parts.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
                result_text = " · ".join(parts)
            else:
                result_text = "(done)"
    elif isinstance(parsed, list):
        items = [x.get("name", str(x)) if isinstance(x, dict) else str(x) for x in parsed]
        result_text = ", ".join(items[:4])
        if len(parsed) > 4:
            result_text += f" (+{len(parsed) - 4} more)"
    else:
        result_text = raw

    cleaned = " ".join(result_text.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def format_tool_detail_text(content: str, max_chars: int = 8_000) -> str:
    """Format full tool output for inspection (pretty JSON when possible)."""

    if not content:
        return "(empty)"
    parsed = _parse_json_envelope(content)
    text = json.dumps(parsed, ensure_ascii=False, indent=2) if parsed is not None else content
    if len(text) > max_chars:
        omitted = len(text) - max_chars
        return f"{text[:max_chars]}\n... (+{omitted:,} chars omitted)"
    return text


__all__ = [
    "SLASH_COMMANDS",
    "format_duration",
    "format_timestamp",
    "format_tool_detail_text",
    "format_tool_result_preview",
    "format_tool_summary",
    "get_clean_cwd",
    "is_tool_result_error",
    "silence_background_loggers",
    "split_completed_markdown",
]
