"""基于 prompt_toolkit 的非全屏终端输入层。

仅在真实交互式 TTY 且调用方未注入自定义 ``input_fn`` 时启用，保留终端原生滚屏与
鼠标复制，同时补齐标准 ``input()`` 缺失的日常可用能力：
- 多行粘贴不误触发提交（Bracketed Paste），``Alt+Enter`` / ``Ctrl+J`` 手动换行；
- 斜杠命令与 ``/model`` / ``/mcp retry`` / ``/resume`` 参数自动补全；
- 跨会话持久化输入历史（默认 ``~/.agent-desk/cli_history``）；
- ``patch_stdout`` 保护当前输入行不被后台子代理/任务输出冲乱。
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.patch_stdout import patch_stdout
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style

CompletionItem = tuple[str, str]
ItemProvider = Callable[[], Sequence[CompletionItem]]

_PROMPT_STYLE = Style.from_dict(
    {
        "prompt": "bold ansicyan",
        "continuation": "ansibrightblack",
        "completion-menu.completion": "bg:#262626 #e5e5e5",
        "completion-menu.completion.current": "bg:#005f87 #ffffff bold",
        "completion-menu.meta.completion": "bg:#262626 #9e9e9e",
        "completion-menu.meta.completion.current": "bg:#005f87 #d7f0ff",
    }
)


def is_interactive_tty() -> bool:
    """仅当标准输入与输出均连接到真实终端时返回 ``True``。"""

    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


class SlashCommandCompleter(Completer):
    """斜杠命令与常用子参数的非阻塞补全器（仅读内存快照）。"""

    def __init__(
        self,
        commands: Sequence[tuple[str, str]],
        *,
        get_models: ItemProvider | None = None,
        get_mcps: ItemProvider | None = None,
        get_sessions: ItemProvider | None = None,
    ) -> None:
        self._commands: tuple[tuple[str, str], ...] = tuple(
            (spec.split()[0], desc) for spec, desc in commands
        )
        self._get_models = get_models
        self._get_mcps = get_mcps
        self._get_sessions = get_sessions

    def get_completions(
        self,
        document: Document,
        complete_event: object,
    ) -> Iterable[Completion]:
        del complete_event
        text = document.text_before_cursor
        if not text.startswith("/") or "\n" in text:
            return

        if " " not in text:
            prefix = text.lower()
            for cmd, desc in self._commands:
                if cmd.startswith(prefix):
                    yield Completion(cmd, start_position=-len(text), display_meta=desc)
            return

        head, rest = text.split(" ", 1)
        cmd = head.lower()
        arg = rest.lstrip()

        if cmd in ("/model", "/models") and self._get_models is not None and " " not in arg:
            yield from self._match_items(self._get_models(), arg)
            return

        if cmd in ("/mcp", "/mcps"):
            if " " not in arg:
                if "retry".startswith(arg.lower()):
                    yield Completion(
                        "retry ",
                        start_position=-len(arg),
                        display="retry",
                        display_meta="Retry connecting an MCP server",
                    )
            elif arg.lower().startswith("retry ") and self._get_mcps is not None:
                sub = arg[6:].lstrip()
                if " " not in sub:
                    yield from self._match_items(self._get_mcps(), sub)
            return

        if cmd == "/resume" and self._get_sessions is not None and " " not in arg:
            yield from self._match_items(self._get_sessions(), arg)

    @staticmethod
    def _match_items(items: Sequence[CompletionItem], prefix: str) -> Iterable[Completion]:
        low = prefix.lower()
        for value, meta in items:
            if value.lower().startswith(low) or low in meta.lower():
                yield Completion(value, start_position=-len(prefix), display_meta=meta)


def _build_key_bindings() -> KeyBindings:
    kb = KeyBindings()

    @kb.add("enter")
    def _submit_or_accept(event: KeyPressEvent) -> None:
        buf = event.current_buffer
        state = buf.complete_state
        if state is not None and state.current_completion is not None:
            buf.apply_completion(state.current_completion)
            return
        buf.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _insert_newline(event: KeyPressEvent) -> None:
        event.current_buffer.insert_text("\n")

    return kb


def _load_history(history_path: Path | None) -> History:
    path = history_path or (Path.home() / ".agent-desk" / "cli_history")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return FileHistory(str(path))
    except OSError:
        return InMemoryHistory()


class PromptInput:
    """面向非全屏 REPL 的双会话输入包装：主输入带历史/补全，内联确认无污染。"""

    def __init__(
        self,
        *,
        commands: Sequence[tuple[str, str]],
        get_models: ItemProvider | None = None,
        get_mcps: ItemProvider | None = None,
        get_sessions: ItemProvider | None = None,
        history_path: Path | None = None,
    ) -> None:
        self._completer = SlashCommandCompleter(
            commands,
            get_models=get_models,
            get_mcps=get_mcps,
            get_sessions=get_sessions,
        )
        self._main_session: PromptSession[str] = PromptSession(
            history=_load_history(history_path),
            completer=self._completer,
            complete_while_typing=True,
            complete_style=CompleteStyle.COLUMN,
            key_bindings=_build_key_bindings(),
            multiline=True,
            prompt_continuation=FormattedText([("class:continuation", "· ")]),
            reserve_space_for_menu=0,
            style=_PROMPT_STYLE,
        )
        self._inline_session: PromptSession[str] = PromptSession(
            history=InMemoryHistory(),
            multiline=False,
            style=_PROMPT_STYLE,
        )

    def prompt_main(self, prompt_text: str = "❯ ") -> str:
        """读取主对话输入（支持粘贴多行、Alt+Enter/Ctrl+J 换行与斜杠补全）。"""

        with patch_stdout(raw=True):
            return self._main_session.prompt(FormattedText([("class:prompt", prompt_text)]))

    def prompt_inline(self, prompt_text: str) -> str:
        """读取单行交互输入（审批 / ask_user / 确认），不写入主对话历史。"""

        with patch_stdout(raw=True):
            return self._inline_session.prompt(prompt_text)


__all__ = ["PromptInput", "SlashCommandCompleter", "is_interactive_tty"]
