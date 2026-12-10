"""``edit_file`` workspace Meta Tool."""

from __future__ import annotations

import asyncio
import difflib
import re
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
    FileModifiedExternallyError,
    FileNotReadError,
    WorkspaceFileGuard,
    hash_text,
)
from agent.core.infrastructure.project_settings import atomic_write

MAX_DIFF_CHARS = 4000
_CAT_N_PREFIX_RE = re.compile(r"(?m)^\s*\d+\t")


EDIT_FILE_DEFINITION = ToolMetadata(
    name="edit_file",
    description=(
        "Replace an exact snippet in an existing UTF-8 file by absolute path. "
        "Requires calling read_file on that path first in this session (enforced "
        "by full-file SHA-256 optimistic concurrency control). old_text must "
        "occur exactly once unless replace_all is true; an empty new_text "
        "deletes the matched snippet. Writes atomically and returns a compact "
        "unified diff."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "pattern": "^\\s*(/|~)",
                "description": "Absolute file path.",
            },
            "old_text": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Exact existing text to replace (must occur once unless "
                    "replace_all is true). Strip cat -n line-number prefixes."
                ),
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text; an empty string deletes old_text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence of old_text when true (default false).",
            },
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
)


def _match_line_numbers(text: str, needle: str, *, limit: int = 10) -> list[int]:
    """返回 ``needle`` 在 ``text`` 中出现位置的 1-based 行号（最多 ``limit`` 个）。"""

    lines: list[int] = []
    start = 0
    while len(lines) < limit:
        idx = text.find(needle, start)
        if idx < 0:
            break
        lines.append(text.count("\n", 0, idx) + 1)
        start = idx + max(len(needle), 1)
    return lines


def _find_closest_line_window(text: str, needle: str) -> tuple[int, int] | None:
    """在匹配失败时给出最相似的行区间提示（只做诊断，绝不做静默模糊修改）。"""

    file_lines = text.splitlines()
    needle_lines = needle.splitlines()
    if not file_lines or not needle_lines or len(file_lines) > 5000 or len(needle_lines) > 200:
        return None

    win = len(needle_lines)
    norm_needle = "\n".join(line.strip() for line in needle_lines)
    if not norm_needle:
        return None
    norm_file = [line.strip() for line in file_lines]

    first_needle_line = needle_lines[0].strip()
    candidates: list[int] = []
    if first_needle_line:
        for idx, line in enumerate(norm_file):
            if first_needle_line in line or line in first_needle_line:
                candidates.append(idx)
    if not candidates:
        step = 1 if len(file_lines) <= 600 else max(1, win // 2)
        candidates = list(range(0, max(1, len(file_lines) - win + 1), step))

    best_ratio = 0.0
    best_start = 0
    for start in candidates[:400]:
        end = min(len(norm_file), start + win)
        chunk = "\n".join(norm_file[start:end])
        ratio = difflib.SequenceMatcher(None, norm_needle, chunk).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_start = start

    if best_ratio < 0.45:
        return None
    return best_start + 1, min(len(file_lines), best_start + win)


def _diagnose_missing_match(text: str, old_text: str) -> str:
    hints: list[str] = []
    if _CAT_N_PREFIX_RE.search(old_text):
        hints.append("strip cat -n line-number prefixes (e.g. '   42\\t') from old_text")
    closest = _find_closest_line_window(text, old_text)
    if closest is not None:
        start_line, end_line = closest
        if start_line == end_line:
            hints.append(f"closest match near line {start_line}")
        else:
            hints.append(f"closest lines in file: L{start_line}-L{end_line}")
    return f" ({'; '.join(hints)})" if hints else ""


def _build_unified_diff(
    path: Path,
    before: str,
    after: str,
    *,
    max_chars: int = MAX_DIFF_CHARS,
) -> tuple[str, int, int]:
    """生成紧凑 unified diff 并统计增删行数。"""

    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path.name}",
            tofile=f"b/{path.name}",
            n=2,
        )
    )
    added = 0
    removed = 0
    for line in diff_lines:
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1

    rendered = "".join(diff_lines)
    if len(rendered) > max_chars:
        rendered = rendered[:max_chars] + "\n... (diff truncated)"
    return rendered, added, removed


class EditFileTool(AgentTool):
    """Atomically replace exact text inside an existing file under strict SHA-256 OCC."""

    def __init__(
        self,
        *,
        max_file_chars: int = DEFAULT_MAX_FILE_CHARS,
        file_guard: WorkspaceFileGuard | None = None,
    ) -> None:
        self._max_file_chars = max(1, max_file_chars)
        self._file_guard = file_guard if file_guard is not None else WorkspaceFileGuard()

    @property
    def definition(self) -> ToolMetadata:
        return EDIT_FILE_DEFINITION

    async def aexecute(
        self,
        arguments: Mapping[str, object],
        *,
        context: ToolContext,
    ) -> ToolResult:
        try:
            path = absolute_user_path(arguments.get("path"))
            old_text: str = arguments["old_text"]  # type: ignore[assignment]
            new_text: str = arguments["new_text"]  # type: ignore[assignment]
            replace_all = bool(arguments.get("replace_all", False))
            return await asyncio.to_thread(
                self._edit,
                path,
                old_text,
                new_text,
                replace_all,
                context.caller_session_id,
            )
        except FileNotReadError as exc:
            return error_result("file_not_read", str(exc))
        except FileModifiedExternallyError as exc:
            return error_result("file_modified_externally", str(exc))
        except (OSError, UnicodeError, ValueError) as exc:
            return error_result("edit_file_failed", str(exc))

    def _edit(
        self,
        path: Path,
        old_text: str,
        new_text: str,
        replace_all: bool,
        session_id: str,
    ) -> ToolResult:
        with self._file_guard.lock_path(path):
            if not path.is_file():
                raise FileNotFoundError(f"not a readable regular file: {path.as_posix()}")

            expected = self._file_guard.expected_hash(session_id=session_id, path=path)
            try:
                with path.open("r", encoding="utf-8", newline="") as handle:
                    existing = handle.read(self._max_file_chars + 1)
            except UnicodeDecodeError as exc:
                raise ValueError("target file is not valid UTF-8 text") from exc

            if len(existing) > self._max_file_chars:
                return error_result(
                    "file_too_large", f"File exceeds the {self._max_file_chars}-char edit limit"
                )

            if expected is None:
                raise FileNotReadError(
                    f"file has not been read in this session; call read_file on "
                    f"{path.as_posix()} before editing"
                )

            if hash_text(existing) != expected:
                raise FileModifiedExternallyError(
                    f"file changed on disk since your last read (possibly modified by "
                    f"another agent or command); call read_file on {path.as_posix()} "
                    "again before editing"
                )

            target_old = old_text
            target_new = new_text
            occurrences = existing.count(target_old)

            # 兼容 CRLF 文件：磁盘为 CRLF 而调用方传 LF 时保持原文件行尾精确匹配。
            pure_crlf = "\r\n" in existing and "\n" not in existing.replace("\r\n", "")
            if (
                occurrences == 0
                and "\r\n" in existing
                and "\r\n" not in target_old
                and "\n" in target_old
            ):
                crlf_old = target_old.replace("\n", "\r\n")
                crlf_count = existing.count(crlf_old)
                if crlf_count > 0:
                    target_old = crlf_old
                    target_new = target_new.replace("\n", "\r\n")
                    occurrences = crlf_count
            elif (
                occurrences > 0
                and pure_crlf
                and "\r\n" not in target_new
                and "\n" in target_new
            ):
                target_new = target_new.replace("\n", "\r\n")

            if occurrences == 0:
                hint = _diagnose_missing_match(existing, old_text)
                raise ValueError(
                    f"old_text not found in {path.name}; found 0 occurrences{hint}"
                )
            if not replace_all and occurrences != 1:
                lines = _match_line_numbers(existing, target_old, limit=10)
                line_desc = ", ".join(str(n) for n in lines)
                suffix = ", ..." if occurrences > len(lines) else ""
                raise ValueError(
                    f"old_text must occur exactly once; found {occurrences} occurrences "
                    f"(lines {line_desc}{suffix}); include more surrounding context or "
                    "set replace_all=true"
                )

            replacements = occurrences if replace_all else 1
            updated_chars = len(existing) + replacements * (len(target_new) - len(target_old))
            if updated_chars > self._max_file_chars:
                return error_result(
                    "file_too_large", f"Result exceeds the {self._max_file_chars}-char edit limit"
                )

            updated = existing.replace(target_old, target_new, replacements)
            atomic_write(path, updated, preserve_mode=True)

            self._file_guard.record_write(
                session_id=session_id,
                path=path,
                content_hash=hash_text(updated),
            )

        diff_text, added, removed = _build_unified_diff(path, existing, updated)
        return ok_result(
            {
                "path": path.as_posix(),
                "chars_written": len(updated),
                "replacements": replacements,
                "lines_added": added,
                "lines_removed": removed,
                "diff": diff_text,
            }
        )


__all__ = ["EDIT_FILE_DEFINITION", "EditFileTool", "MAX_DIFF_CHARS"]
