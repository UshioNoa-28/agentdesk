"""``read_file`` workspace Meta Tool."""

from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

from agent.core.domain.tools import (
    AgentTool,
    ToolContext,
    ToolMetadata,
    ToolResult,
    error_result,
    ok_result,
)
from agent.core.infrastructure.metatools.workspace._base import (
    DEFAULT_MAX_FILE_CHARS,
    absolute_user_path,
)
from agent.core.infrastructure.metatools.workspace.file_guard import (
    WorkspaceFileGuard,
)

MAX_OUTPUT_CHARS = 256 * 1024

READ_FILE_DEFINITION = ToolMetadata(
    name="read_file",
    description=(
        "Read a UTF-8 text file by absolute path, optionally bounded by 1-based "
        "line range (start_line/end_line) and max_chars. Every returned line is "
        "prefixed with its true 1-based line number in cat -n style; strip the "
        "prefix before passing content to edit_file. Reading an editable file "
        "records the session SHA-256 snapshot required before edit_file."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "pattern": "^\\s*(/|~)",
                "description": "Absolute file path.",
            },
            "max_chars": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional maximum number of characters to return.",
            },
            "start_line": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional one-based first line to read.",
            },
            "end_line": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional inclusive one-based last line to read.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
)


class ReadFileTool(AgentTool):
    """Read bounded UTF-8 text from a file addressed by absolute path."""

    def __init__(
        self,
        *,
        max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
        file_guard: WorkspaceFileGuard | None = None,
    ) -> None:
        self._max_file_chars = max(1, max_file_chars)
        self._file_guard = file_guard

    @property
    def definition(self) -> ToolMetadata:
        return READ_FILE_DEFINITION

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolResult:
        try:
            path = absolute_user_path(arguments.get("path"))
            max_chars: int = arguments.get("max_chars", MAX_OUTPUT_CHARS)  # type: ignore[assignment]
            max_chars = min(max_chars, MAX_OUTPUT_CHARS)
            start_line: int | None = arguments.get("start_line")  # type: ignore[assignment]
            end_line: int | None = arguments.get("end_line")  # type: ignore[assignment]

            if start_line is not None and end_line is not None and end_line < start_line:
                raise ValueError("end_line must be greater than or equal to start_line")

            payload = await asyncio.to_thread(
                self._read,
                path,
                max_chars,
                start_line,
                end_line,
                context.caller_session_id,
            )
            return ok_result(payload)
        except (OSError, UnicodeError, ValueError) as exc:
            return error_result("read_file_failed", str(exc))

    def _read(
        self,
        path: Path,
        max_chars: int,
        start_line: int | None,
        end_line: int | None,
        session_id: str,
    ) -> dict[str, object]:
        if not path.exists():
            raise FileNotFoundError(f"file not found: {path.as_posix()}")
        if not path.is_file():
            raise IsADirectoryError(f"path is not a regular file: {path.as_posix()}")

        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            size = os.fstat(handle.fileno()).st_size
            # 沿同一 fd 流式逐行读取：仍在可编辑字符上限内时同步算整文件 SHA-256，
            # 确保返回片段与并发防线快照来自同一不可变 inode。
            hasher = (
                hashlib.sha256()
                if self._file_guard is not None and size <= self._max_file_chars * 4
                else None
            )
            result = self._read_slice(
                handle,
                start_line=start_line,
                end_line=end_line,
                max_chars=max_chars,
                hasher=hasher,
            )

        content_hash = result.pop("_content_hash")
        if self._file_guard is not None and isinstance(content_hash, str):
            self._file_guard.record_read(
                session_id=session_id,
                path=path,
                content_hash=content_hash,
            )

        return {
            "path": path.as_posix(),
            "content": result["content"],
            "size_bytes": size,
            "total_lines": result["total_lines"],
            "truncated": result["truncated"],
            "start_line": start_line,
            "end_line": end_line,
        }

    def _update_hash(
        self,
        hasher: hashlib._Hash | None,
        raw_line: str,
        total_chars: int,
    ) -> hashlib._Hash | None:
        if hasher is None or total_chars > self._max_file_chars:
            return None
        hasher.update(raw_line.encode("utf-8"))
        return hasher

    def _read_slice(
        self,
        handle,
        *,
        start_line: int | None,
        end_line: int | None,
        max_chars: int,
        hasher: hashlib._Hash | None,
    ) -> dict[str, object]:
        first_line = start_line or 1
        emitted: list[str] = []
        emitted_chars = 0
        truncated = False
        total_chars = 0
        total_lines = 0
        reached_eof = True

        for lineno, raw_line in enumerate(handle, start=1):
            total_lines = lineno
            total_chars += len(raw_line)
            hasher = self._update_hash(hasher, raw_line, total_chars)

            if lineno < first_line:
                continue
            if end_line is not None and lineno > end_line:
                if hasher is None:
                    reached_eof = False
                    break
                continue
            if truncated:
                if hasher is None:
                    reached_eof = False
                    break
                continue

            remaining = max_chars - emitted_chars
            if remaining <= 0:
                truncated = True
                if hasher is None:
                    reached_eof = False
                    break
                continue

            if len(raw_line) > remaining:
                emitted.append(f"{lineno:6d}\t{raw_line[:remaining]}")
                emitted_chars += remaining
                truncated = True
                if hasher is None:
                    reached_eof = False
                    break
            else:
                emitted.append(f"{lineno:6d}\t{raw_line}")
                emitted_chars += len(raw_line)

        return {
            "content": "".join(emitted),
            "total_lines": total_lines if reached_eof else None,
            "truncated": truncated,
            "_content_hash": hasher.hexdigest() if (reached_eof and hasher is not None) else None,
        }


__all__ = ["READ_FILE_DEFINITION", "ReadFileTool"]
