"""AgentDesk TUI 入口：与 Agent 运行时同进程，支持交互 REPL 与单次执行。"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from tui import __version__
from tui.app import AgentDeskApp
from tui.helpers import silence_background_loggers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentdesk",
        description="AgentDesk non-fullscreen terminal CLI.",
    )
    parser.add_argument(
        "-s",
        "--session",
        default=None,
        help="Resume an existing session by ID.",
    )
    parser.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        help="Automatically resume the most recent main session.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Select a configured model ID on startup.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="Run a single prompt non-interactively and exit (use '-' to read stdin).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"agentdesk {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    silence_background_loggers()

    app = AgentDeskApp(
        session_id=args.session,
        continue_last=args.continue_last,
        initial_model=args.model,
    )
    try:
        if args.prompt is not None:
            prompt_text = sys.stdin.read() if args.prompt == "-" else args.prompt
            return app.run_once(prompt_text)
        app.run()
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
