from __future__ import annotations

import asyncio
import gc
import json
import os
import stat
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from jsonschema import ValidationError, validate

from agent.container.metatools import MetaToolProvider
from agent.core.domain.tools import ToolContext
from agent.core.infrastructure.metatools.workspace import (
    EDIT_FILE_DEFINITION,
    READ_FILE_DEFINITION,
    EditFileTool,
    ReadFileTool,
    WorkspaceFileGuard,
)

_CONTEXT = ToolContext(caller_session_id="workspace-tests")


def _payload(result) -> dict[str, object]:
    payload = json.loads(result.content)
    if not isinstance(payload, dict):
        raise AssertionError(f"tool result is not an object: {payload!r}")
    return payload


def _error_code(payload: dict[str, object]) -> object:
    """取统一信封里的失败码；没有 error 对象就是信封用错了。"""

    error = payload.get("error")
    if not isinstance(error, dict):
        raise AssertionError(f"envelope has no error object: {payload!r}")
    return error.get("code")


def _error_message(payload: dict[str, object]) -> str:
    error = payload.get("error")
    if not isinstance(error, dict):
        raise AssertionError(f"envelope has no error object: {payload!r}")
    return str(error.get("message") or "")


def _assert_rejected_by_schema(
    test: TestCase,
    definition,
    arguments: dict[str, object],
) -> None:
    """参数在进入工具前就该被 definition.parameters 拒掉。"""

    with test.assertRaises(ValidationError):
        validate(instance=arguments, schema=dict(definition.parameters))


def _symlink_or_skip(test: TestCase, link: Path, target: Path | str) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        test.skipTest(f"symbolic links are unavailable: {exc}")


class WorkspaceDefinitionTests(TestCase):
    def test_workspace_definitions_have_strict_path_contracts(self) -> None:
        definitions = (
            READ_FILE_DEFINITION,
            EDIT_FILE_DEFINITION,
        )

        self.assertEqual(
            (
                "read_file",
                "edit_file",
            ),
            tuple(definition.name for definition in definitions),
        )
        for definition in definitions:
            with self.subTest(tool=definition.name):
                self.assertEqual("object", definition.parameters["type"])
                self.assertFalse(definition.parameters.get("additionalProperties"))
                self.assertIn("path", definition.parameters["properties"])
                self.assertIn("path", definition.parameters["required"])

    def test_read_definition_is_pure_slice_read(self) -> None:
        properties = READ_FILE_DEFINITION.parameters["properties"]
        self.assertEqual(
            {
                "path",
                "max_chars",
                "start_line",
                "end_line",
            },
            set(properties),
        )
        _assert_rejected_by_schema(
            self, READ_FILE_DEFINITION, {"path": "/tmp/a.txt", "pattern": "foo"}
        )
        _assert_rejected_by_schema(
            self, READ_FILE_DEFINITION, {"path": "/tmp/a.txt", "context_lines": 1}
        )

    def test_edit_definition_is_pure_replace(self) -> None:
        properties = EDIT_FILE_DEFINITION.parameters["properties"]
        self.assertEqual(
            ["path", "old_text", "new_text"],
            EDIT_FILE_DEFINITION.parameters["required"],
        )
        self.assertEqual({"path", "old_text", "new_text", "replace_all"}, set(properties))
        self.assertNotIn("content", properties)
        self.assertNotIn("operation", properties)
        self.assertNotIn("create", properties)
        self.assertNotIn("edits", properties)
        self.assertIn("read_file", EDIT_FILE_DEFINITION.description)

    def test_edit_definition_rejects_removed_and_missing_arguments(self) -> None:
        _assert_rejected_by_schema(
            self, EDIT_FILE_DEFINITION, {"path": "/tmp/a.txt", "operation": "replace"}
        )
        _assert_rejected_by_schema(
            self,
            EDIT_FILE_DEFINITION,
            {"path": "/tmp/a.txt", "content": "x", "new_text": "y"},
        )
        _assert_rejected_by_schema(
            self, EDIT_FILE_DEFINITION, {"path": "/tmp/a.txt", "new_text": "y"}
        )
        _assert_rejected_by_schema(
            self,
            EDIT_FILE_DEFINITION,
            {"path": "/tmp/a.txt", "old_text": "", "new_text": "y"},
        )


class WorkspacePathContractTests(IsolatedAsyncioTestCase):
    """绝对路径是接口约定：相对路径一律拒之门外，越界交给权限规则管。"""

    async def test_all_path_tools_reject_relative_empty_and_nul_paths(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notes.txt").write_text("relative sentinel", encoding="utf-8")
            cases = (
                ("read_file", ReadFileTool(), {"path": ""}),
                ("edit_file", EditFileTool(), {"path": "", "old_text": "a", "new_text": "b"}),
            )
            paths = (
                "notes.txt",
                "./notes.txt",
                "../notes.txt",
                "nested/../notes.txt",
                r"..\notes.txt",
                r"C:\workspace\notes.txt",
                "bad\x00path",
            )
            for raw_path in paths:
                for name, tool, arguments in cases:
                    call_arguments = dict(arguments, path=raw_path)
                    with self.subTest(tool=name, path=raw_path):
                        payload = _payload(await tool.aexecute(call_arguments, context=_CONTEXT))
                        self.assertFalse(payload["ok"])
                        self.assertTrue(_error_code(payload))

    async def test_absolute_paths_work_anywhere_on_disk(self) -> None:
        with TemporaryDirectory() as elsewhere:
            outside_file = Path(elsewhere) / "notes.txt"
            outside_file.write_text("outside content", encoding="utf-8")

            payload = _payload(
                await ReadFileTool().aexecute({"path": str(outside_file)}, context=_CONTEXT)
            )
            self.assertTrue(payload["ok"])
            self.assertEqual("     1\toutside content", payload["content"])
            self.assertEqual(outside_file.as_posix(), payload["path"])
            self.assertEqual(1, payload["total_lines"])


class ReadFileToolTests(IsolatedAsyncioTestCase):
    async def test_reads_utf8_text_and_inclusive_line_window(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "notes.txt"
            content = "first\nsecond\nthird\n"
            path.write_text(content, encoding="utf-8")

            payload = _payload(
                await ReadFileTool().aexecute(
                    {"path": str(path), "start_line": 2, "end_line": 3},
                    context=_CONTEXT,
                )
            )

            self.assertTrue(payload["ok"])
            self.assertEqual("     2\tsecond\n     3\tthird\n", payload["content"])
            self.assertEqual(len(content.encode("utf-8")), payload["size_bytes"])
            self.assertEqual(3, payload["total_lines"])
            self.assertFalse(payload["truncated"])

            whole = _payload(await ReadFileTool().aexecute({"path": str(path)}, context=_CONTEXT))
            self.assertEqual("     1\tfirst\n     2\tsecond\n     3\tthird\n", whole["content"])
            self.assertEqual(3, whole["total_lines"])

    async def test_max_chars_marks_file_truncation_without_splitting_multibyte_chars(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "large.txt"
            path.write_text("你好世界abc", encoding="utf-8")
            payload = _payload(
                await ReadFileTool().aexecute({"path": str(path), "max_chars": 3}, context=_CONTEXT)
            )

            self.assertTrue(payload["ok"])
            self.assertEqual("     1\t你好世", payload["content"])
            self.assertTrue(payload["truncated"])

    async def test_large_file_late_line_slice_does_not_return_empty(self) -> None:
        """大文件超过 max_file_chars 时，按 start_line/end_line 读取后段仍应精准返回。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "big.log"
            lines = [f"row-{idx:03d}\n" for idx in range(1, 101)]
            path.write_text("".join(lines), encoding="utf-8")

            payload = _payload(
                await ReadFileTool(max_file_chars=64).aexecute(
                    {"path": str(path), "start_line": 95, "end_line": 97},
                    context=_CONTEXT,
                )
            )
            self.assertTrue(payload["ok"])
            self.assertFalse(payload["truncated"])
            self.assertEqual(
                "    95\trow-095\n    96\trow-096\n    97\trow-097\n",
                payload["content"],
            )

    async def test_rejects_directory_and_invalid_line_range(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "folder"
            folder.mkdir()
            sample = root / "sample.txt"
            sample.write_text("a\nb\n", encoding="utf-8")
            tool = ReadFileTool()
            for args in (
                {"path": str(folder)},
                {"path": str(sample), "start_line": 3, "end_line": 1},
            ):
                with self.subTest(args=args):
                    payload = _payload(await tool.aexecute(args, context=_CONTEXT))
                    self.assertFalse(payload["ok"])
                    self.assertEqual("read_file_failed", _error_code(payload))

    async def test_internal_file_symlink_can_be_read(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "target.txt").write_text("through link", encoding="utf-8")
            alias = root / "alias.txt"
            _symlink_or_skip(self, alias, root / "target.txt")

            payload = _payload(
                await ReadFileTool().aexecute({"path": str(alias)}, context=_CONTEXT)
            )

            self.assertTrue(payload["ok"])
            self.assertEqual("     1\tthrough link", payload["content"])
            self.assertEqual(alias.as_posix(), payload["path"])


def _workspace_tools(
    *,
    max_file_chars: int | None = None,
    file_guard: WorkspaceFileGuard | None = None,
) -> tuple[ReadFileTool, EditFileTool, WorkspaceFileGuard]:
    guard = file_guard if file_guard is not None else WorkspaceFileGuard()
    kwargs: dict[str, object] = {"file_guard": guard}
    if max_file_chars is not None:
        kwargs["max_file_chars"] = max_file_chars
    return ReadFileTool(**kwargs), EditFileTool(**kwargs), guard  # type: ignore[arg-type]


class EditFileToolTests(IsolatedAsyncioTestCase):
    async def test_replace_is_atomic_preserves_mode_and_returns_diff(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "target.txt"
            path.write_text("old\n", encoding="utf-8")
            os.chmod(path, 0o640)
            old_inode = path.stat().st_ino
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            payload = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "old", "new_text": "new"},
                    context=_CONTEXT,
                )
            )

            self.assertTrue(payload["ok"])
            self.assertEqual("new\n", path.read_text(encoding="utf-8"))
            self.assertEqual(4, payload["chars_written"])
            self.assertEqual(1, payload["replacements"])
            self.assertEqual(1, payload["lines_added"])
            self.assertEqual(1, payload["lines_removed"])
            self.assertIn("-old", str(payload["diff"]))
            self.assertIn("+new", str(payload["diff"]))
            self.assertEqual(0o640, stat.S_IMODE(path.stat().st_mode))
            self.assertNotEqual(old_inode, path.stat().st_ino)
            self.assertEqual([], list(root.glob(".*.agentdesk-tmp")))

    async def test_replace_requires_exactly_one_match_and_reports_diagnostics(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.txt"
            path.write_text("port=8000\nmode=dev\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            missing = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "port=8001", "new_text": "x"},
                    context=_CONTEXT,
                )
            )
            self.assertFalse(missing["ok"])
            self.assertEqual("edit_file_failed", _error_code(missing))
            self.assertIn("line 1", _error_message(missing))
            self.assertEqual("port=8000\nmode=dev\n", path.read_text(encoding="utf-8"))

            cat_n_mistake = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "     1\tport=8000", "new_text": "x"},
                    context=_CONTEXT,
                )
            )
            self.assertFalse(cat_n_mistake["ok"])
            self.assertIn("cat -n", _error_message(cat_n_mistake))

            path.write_text("dup\nmid\ndup\n", encoding="utf-8")
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)
            duplicated = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "dup", "new_text": "x"},
                    context=_CONTEXT,
                )
            )
            self.assertFalse(duplicated["ok"])
            self.assertEqual("edit_file_failed", _error_code(duplicated))
            self.assertIn("lines 1, 3", _error_message(duplicated))
            self.assertEqual("dup\nmid\ndup\n", path.read_text(encoding="utf-8"))

    async def test_replace_all_replaces_every_occurrence(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vars.py"
            path.write_text("foo = 1\nbar = foo + foo\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            res = _payload(
                await edit_tool.aexecute(
                    {
                        "path": str(path),
                        "old_text": "foo",
                        "new_text": "baz",
                        "replace_all": True,
                    },
                    context=_CONTEXT,
                )
            )
            self.assertTrue(res["ok"])
            self.assertEqual(3, res["replacements"])
            self.assertEqual("baz = 1\nbar = baz + baz\n", path.read_text(encoding="utf-8"))

    async def test_crlf_file_matches_lf_snippet_and_preserves_crlf(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "win.txt"
            path.write_bytes(b"line1\r\nline2\r\nline3\r\n")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            res = _payload(
                await edit_tool.aexecute(
                    {
                        "path": str(path),
                        "old_text": "line1\nline2",
                        "new_text": "LINE1\nLINE2",
                    },
                    context=_CONTEXT,
                )
            )
            self.assertTrue(res["ok"])
            self.assertEqual(b"LINE1\r\nLINE2\r\nline3\r\n", path.read_bytes())

    async def test_empty_new_text_deletes_the_snippet(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.txt"
            path.write_text("a=1\nb=2\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            payload = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "b=2\n", "new_text": ""},
                    context=_CONTEXT,
                )
            )

            self.assertTrue(payload["ok"])
            self.assertEqual("a=1\n", path.read_text(encoding="utf-8"))

    async def test_failed_replace_keeps_file_untouched_and_cleans_temp(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "config.txt"
            path.write_text("port=8000\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            with patch(
                "agent.core.infrastructure.metatools.workspace.os.replace",
                side_effect=OSError("injected replace failure"),
            ):
                failed = _payload(
                    await edit_tool.aexecute(
                        {
                            "path": str(path),
                            "old_text": "port=8000",
                            "new_text": "x",
                        },
                        context=_CONTEXT,
                    )
                )

            self.assertFalse(failed["ok"])
            self.assertEqual("port=8000\n", path.read_text(encoding="utf-8"))
            self.assertEqual([], list(root.glob(".config.txt.*.agentdesk-tmp")))

            # 失败替换不会污染本会话哈希，恢复后可直接重试成功。
            retried = _payload(
                await edit_tool.aexecute(
                    {
                        "path": str(path),
                        "old_text": "port=8000",
                        "new_text": "port=9000",
                    },
                    context=_CONTEXT,
                )
            )
            self.assertTrue(retried["ok"])
            self.assertEqual("port=9000\n", path.read_text(encoding="utf-8"))

    async def test_missing_file_and_directory_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "folder").mkdir()
            tool = EditFileTool()

            missing = _payload(
                await tool.aexecute(
                    {"path": str(root / "missing.txt"), "old_text": "a", "new_text": "b"},
                    context=_CONTEXT,
                )
            )
            directory_payload = _payload(
                await tool.aexecute(
                    {"path": str(root / "folder"), "old_text": "a", "new_text": "b"},
                    context=_CONTEXT,
                )
            )

            self.assertFalse(missing["ok"])
            self.assertEqual("edit_file_failed", _error_code(missing))
            self.assertFalse(directory_payload["ok"])
            self.assertEqual("edit_file_failed", _error_code(directory_payload))
            self.assertTrue((root / "folder").is_dir())

    async def test_replace_via_internal_symlink_replaces_link_not_target(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target.txt"
            link = root / "link.txt"
            target.write_text("keep target", encoding="utf-8")
            _symlink_or_skip(self, link, target)
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(link)}, context=_CONTEXT)

            payload = _payload(
                await edit_tool.aexecute(
                    {"path": str(link), "old_text": "keep", "new_text": "new"},
                    context=_CONTEXT,
                )
            )

            self.assertTrue(payload["ok"])
            self.assertFalse(link.is_symlink())
            self.assertEqual("new target", link.read_text(encoding="utf-8"))
            self.assertEqual("keep target", target.read_text(encoding="utf-8"))


class WorkspaceFileGuardConcurrencyTests(IsolatedAsyncioTestCase):
    """验证 read-before-edit、整文件哈希 OCC 与按路径短锁。"""

    async def test_edit_without_prior_read_fails_closed(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "app.py"
            path.write_text("x = 1\n", encoding="utf-8")
            _, edit_tool, _ = _workspace_tools()

            payload = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "x = 1", "new_text": "x = 2"},
                    context=_CONTEXT,
                )
            )

            self.assertFalse(payload["ok"])
            self.assertEqual("file_not_read", _error_code(payload))
            self.assertEqual("x = 1\n", path.read_text(encoding="utf-8"))

    async def test_windowed_and_truncated_reads_still_record_full_file_hash(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "app.py"
            path.write_text("line1\nline2\nline3\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()

            # 仅读部分字符（truncated=True）但文件在可编辑上限内，仍能基于完整哈希编辑。
            partial_read = _payload(
                await read_tool.aexecute(
                    {"path": str(path), "max_chars": 5, "start_line": 1, "end_line": 1},
                    context=_CONTEXT,
                )
            )
            self.assertTrue(partial_read["ok"])
            self.assertTrue(partial_read["truncated"])

            edited = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "line3", "new_text": "LINE3"},
                    context=_CONTEXT,
                )
            )
            self.assertTrue(edited["ok"])
            self.assertEqual("line1\nline2\nLINE3\n", path.read_text(encoding="utf-8"))

            # 同会话连续第二次编辑直接沿用上次写入更新的哈希，无需重读。
            edited_again = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "line1", "new_text": "LINE1"},
                    context=_CONTEXT,
                )
            )
            self.assertTrue(edited_again["ok"])
            self.assertEqual("LINE1\nline2\nLINE3\n", path.read_text(encoding="utf-8"))

    async def test_truncated_large_read_still_allows_editing(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "CHANGES"
            body = "x" * (300 * 1024)
            path.write_text("old\n" + body, encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()

            read = _payload(await read_tool.aexecute({"path": str(path)}, context=_CONTEXT))
            self.assertTrue(read["truncated"])
            self.assertEqual(256 * 1024 - len("old\n"), str(read["content"]).count("x"))

            args = {"path": str(path), "old_text": "old\n", "new_text": "new\n"}
            edited = _payload(await edit_tool.aexecute(args, context=_CONTEXT))
            self.assertTrue(edited["ok"])
            self.assertEqual("new\n" + body, path.read_text(encoding="utf-8"))

    async def test_oversized_file_can_be_read_but_not_edited(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "big.txt"
            original = "0123456789abcdef"
            path.write_text(original, encoding="utf-8")
            read_tool, edit_tool, guard = _workspace_tools(max_file_chars=8)

            read = _payload(await read_tool.aexecute({"path": str(path)}, context=_CONTEXT))
            self.assertEqual(f"     1\t{original}", read["content"])
            self.assertIsNone(guard.expected_hash(session_id=_CONTEXT.caller_session_id, path=path))

            args = {"path": str(path), "old_text": "0", "new_text": "x"}
            edited = _payload(await edit_tool.aexecute(args, context=_CONTEXT))
            self.assertEqual("file_too_large", _error_code(edited))
            self.assertEqual(original, path.read_text(encoding="utf-8"))

    async def test_replacement_exceeding_file_limit_does_not_write(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "app.txt"
            path.write_text("abcabc", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools(max_file_chars=8)
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            payload = _payload(
                await edit_tool.aexecute(
                    {
                        "path": str(path),
                        "old_text": "abc",
                        "new_text": "abcde",
                        "replace_all": True,
                    },
                    context=_CONTEXT,
                )
            )
            self.assertFalse(payload["ok"])
            self.assertEqual("file_too_large", _error_code(payload))
            self.assertEqual("abcabc", path.read_text(encoding="utf-8"))

    async def test_detects_cross_session_and_external_modifications(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "shared.py"
            path.write_text("a = 1\nb = 2\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            ctx_a = ToolContext(caller_session_id="agent-a")
            ctx_b = ToolContext(caller_session_id="agent-b")

            await read_tool.aexecute({"path": str(path)}, context=ctx_a)
            await read_tool.aexecute({"path": str(path)}, context=ctx_b)

            # Agent A 先改成功。
            res_a = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "a = 1", "new_text": "a = 10"},
                    context=ctx_a,
                )
            )
            self.assertTrue(res_a["ok"])

            # Agent B 即使改的是不同行，但磁盘哈希已变，必须被 OCC 拦下防盲改。
            res_b = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "b = 2", "new_text": "b = 20"},
                    context=ctx_b,
                )
            )
            self.assertFalse(res_b["ok"])
            self.assertEqual("file_modified_externally", _error_code(res_b))
            self.assertEqual("a = 10\nb = 2\n", path.read_text(encoding="utf-8"))

            # Agent B 重新 read_file 后即可基于最新版本编辑成功。
            await read_tool.aexecute({"path": str(path)}, context=ctx_b)
            res_b_retry = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "b = 2", "new_text": "b = 20"},
                    context=ctx_b,
                )
            )
            self.assertTrue(res_b_retry["ok"])
            self.assertEqual("a = 10\nb = 20\n", path.read_text(encoding="utf-8"))

            # 外部直接改盘（模拟 bash 重定向/外部进程）也会被 Agent B 察觉。
            path.write_text("a = 10\nb = 99\n", encoding="utf-8")
            res_ext = _payload(
                await edit_tool.aexecute(
                    {"path": str(path), "old_text": "a = 10", "new_text": "a = 100"},
                    context=ctx_b,
                )
            )
            self.assertFalse(res_ext["ok"])
            self.assertEqual("file_modified_externally", _error_code(res_ext))

    async def test_concurrent_cross_session_edits_serialize_without_lost_update(self) -> None:
        """两个 Agent 同时对同一文件发起 edit_file：路径短锁确保严格一胜一败，绝不丢更新。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "race.py"
            path.write_text("a = 1\nb = 2\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            ctx_a = ToolContext(caller_session_id="agent-a")
            ctx_b = ToolContext(caller_session_id="agent-b")

            await read_tool.aexecute({"path": str(path)}, context=ctx_a)
            await read_tool.aexecute({"path": str(path)}, context=ctx_b)

            real_replace = os.replace
            entered = threading.Event()
            in_replace = 0
            max_in_replace = 0
            counter_lock = threading.Lock()

            def _slow_replace(src, dst):
                nonlocal in_replace, max_in_replace
                with counter_lock:
                    in_replace += 1
                    max_in_replace = max(max_in_replace, in_replace)
                entered.set()
                time.sleep(0.05)
                try:
                    return real_replace(src, dst)
                finally:
                    with counter_lock:
                        in_replace -= 1

            with patch(
                "agent.core.infrastructure.metatools.workspace.os.replace",
                side_effect=_slow_replace,
            ):
                res_a, res_b = await asyncio.gather(
                    edit_tool.aexecute(
                        {"path": str(path), "old_text": "a = 1", "new_text": "a = 10"},
                        context=ctx_a,
                    ),
                    edit_tool.aexecute(
                        {"path": str(path), "old_text": "b = 2", "new_text": "b = 20"},
                        context=ctx_b,
                    ),
                )

            payloads = [_payload(res_a), _payload(res_b)]
            succeeded = [item for item in payloads if item["ok"]]
            failed = [item for item in payloads if not item["ok"]]
            self.assertEqual(1, max_in_replace)
            self.assertEqual(1, len(succeeded))
            self.assertEqual(1, len(failed))
            self.assertEqual("file_modified_externally", _error_code(failed[0]))
            final_text = path.read_text(encoding="utf-8")
            self.assertIn(final_text, {"a = 10\nb = 2\n", "a = 1\nb = 20\n"})

    async def test_concurrent_same_session_edits_preserve_both_non_overlapping_changes(
        self,
    ) -> None:
        """同会话同轮对同一文件的两处不重叠 edit_file 经路径短锁串行落盘，两处改动都保留。"""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "same.py"
            path.write_text("a = 1\nb = 2\n", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(path)}, context=_CONTEXT)

            res_1, res_2 = await asyncio.gather(
                edit_tool.aexecute(
                    {"path": str(path), "old_text": "a = 1", "new_text": "a = 10"},
                    context=_CONTEXT,
                ),
                edit_tool.aexecute(
                    {"path": str(path), "old_text": "b = 2", "new_text": "b = 20"},
                    context=_CONTEXT,
                ),
            )

            self.assertTrue(_payload(res_1)["ok"])
            self.assertTrue(_payload(res_2)["ok"])
            self.assertEqual("a = 10\nb = 20\n", path.read_text(encoding="utf-8"))

    async def test_concurrent_edits_on_different_files_run_in_parallel(self) -> None:
        """不同文件的路径锁互不阻塞：Barrier(2) 若使用全局大锁会超时死锁。"""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            f1 = root / "one.txt"
            f2 = root / "two.txt"
            f1.write_text("old1", encoding="utf-8")
            f2.write_text("old2", encoding="utf-8")
            read_tool, edit_tool, _ = _workspace_tools()
            await read_tool.aexecute({"path": str(f1)}, context=_CONTEXT)
            await read_tool.aexecute({"path": str(f2)}, context=_CONTEXT)

            barrier = threading.Barrier(2, timeout=2.0)
            real_replace = os.replace

            def _barrier_replace(src, dst):
                barrier.wait()
                return real_replace(src, dst)

            with patch(
                "agent.core.infrastructure.metatools.workspace.os.replace",
                side_effect=_barrier_replace,
            ):
                r1, r2 = await asyncio.gather(
                    edit_tool.aexecute(
                        {"path": str(f1), "old_text": "old1", "new_text": "new1"},
                        context=_CONTEXT,
                    ),
                    edit_tool.aexecute(
                        {"path": str(f2), "old_text": "old2", "new_text": "new2"},
                        context=_CONTEXT,
                    ),
                )

            self.assertTrue(_payload(r1)["ok"])
            self.assertTrue(_payload(r2)["ok"])
            self.assertEqual("new1", f1.read_text(encoding="utf-8"))
            self.assertEqual("new2", f2.read_text(encoding="utf-8"))

    async def test_parent_symlink_alias_shares_snapshot_and_weak_locks_reclaim(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            real_dir = root / "real"
            real_dir.mkdir()
            link_dir = root / "link"
            _symlink_or_skip(self, link_dir, real_dir)

            real_file = real_dir / "item.txt"
            alias_file = link_dir / "item.txt"
            real_file.write_text("before", encoding="utf-8")

            read_tool, edit_tool, guard = _workspace_tools()
            await read_tool.aexecute({"path": str(alias_file)}, context=_CONTEXT)

            edited = _payload(
                await edit_tool.aexecute(
                    {"path": str(real_file), "old_text": "before", "new_text": "after"},
                    context=_CONTEXT,
                )
            )
            self.assertTrue(edited["ok"])
            self.assertEqual("after", real_file.read_text(encoding="utf-8"))

            gc.collect()
            self.assertEqual(0, len(guard._path_locks))

    def test_meta_tool_provider_shares_single_file_guard(self) -> None:
        provider = MetaToolProvider()
        guard = provider.provide_workspace_file_guard()
        read_tool = provider.provide_read_file(guard)
        edit_tool = provider.provide_edit_file(guard)
        assert isinstance(read_tool, ReadFileTool)
        assert isinstance(edit_tool, EditFileTool)
        self.assertIs(read_tool._file_guard, guard)
        self.assertIs(edit_tool._file_guard, guard)


__all__ = [
    "EditFileToolTests",
    "ReadFileToolTests",
    "WorkspaceDefinitionTests",
    "WorkspaceFileGuardConcurrencyTests",
    "WorkspacePathContractTests",
]
