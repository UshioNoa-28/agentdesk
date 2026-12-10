"""Linux Bubblewrap 沙箱模块（agent/modules/sandbox）测试。"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from agent.core.application.graph.agent_graph import AgentGraph
from agent.core.domain.model_messages import ModelMessage, ModelTurn, ToolCall
from agent.core.domain.tools import AgentTool, ToolContext, ToolMetadata, ToolResult, ok_result
from agent.core.infrastructure.metatools.shell.bash import BashTool
from agent.core.infrastructure.metatools.workspace.edit_file import EditFileTool
from agent.core.infrastructure.metatools.workspace.file_guard import WorkspaceFileGuard
from agent.core.infrastructure.metatools.workspace.read_file import ReadFileTool
from agent.modules.sandbox import (
    BubblewrapSandbox,
    SandboxConfig,
    SandboxGrant,
    SandboxMode,
    SandboxRequestMode,
    SandboxUnavailableError,
    build_bwrap_argv,
    load_sandbox_config,
    parse_command_sandbox_args,
)


class SandboxConfigAndArgvTests(TestCase):
    def test_defaults_when_no_settings_file_exists(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp) / "project"
            ws.mkdir()
            cfg = load_sandbox_config(ws, home=Path(tmp))

            self.assertEqual(SandboxMode.DEFAULT, cfg.mode)
            self.assertFalse(cfg.network)
            self.assertEqual((), cfg.writable_paths)
            self.assertEqual((".agent-desk", ".git/hooks"), cfg.readonly_paths)
            self.assertEqual((), cfg.allowed_mcps)

    def test_settings_discovery_merges_home_and_workspace_layers(self) -> None:
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            ws = home / "work" / "repo"
            (home / ".agent-desk").mkdir(parents=True)
            (ws / ".agent-desk").mkdir(parents=True)
            cache_dir = home / ".cache" / "uv"
            cache_dir.mkdir(parents=True)

            (home / ".agent-desk" / "settings.json").write_text(
                json.dumps(
                    {
                        "sandbox": {
                            "mode": "bypass",
                            "network": False,
                            "writable_paths": [str(cache_dir)],
                            "allowed_mcps": ["docs"],
                        }
                    }
                ),
                encoding="utf-8",
            )
            (ws / ".agent-desk" / "settings.json").write_text(
                json.dumps(
                    {
                        "sandbox": {
                            "mode": "default",
                            "network": True,
                            "allowed_mcps": ["github"],
                        }
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_sandbox_config(ws, home=home)

            self.assertEqual(SandboxMode.DEFAULT, cfg.mode)
            self.assertTrue(cfg.network)
            self.assertEqual((cache_dir.resolve().as_posix(),), cfg.writable_paths)
            self.assertEqual(("docs", "github"), cfg.allowed_mcps)

    def test_build_bwrap_argv_default_expanded_unsandboxed_and_missing_bwrap_fails(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            extra = root / "extra_cache"
            (ws / ".agent-desk").mkdir(parents=True)
            (ws / ".git" / "hooks").mkdir(parents=True)
            extra.mkdir()

            cfg = SandboxConfig(
                mode=SandboxMode.DEFAULT,
                network=False,
            )

            default_argv = build_bwrap_argv(
                "pytest -q",
                workspace_root=ws,
                config=cfg,
                mode=SandboxRequestMode.DEFAULT,
                bwrap_bin="/usr/bin/bwrap",
            )
            self.assertEqual("/usr/bin/bwrap", default_argv[0])
            self.assertIn("--unshare-net", default_argv)
            self.assertIn("--die-with-parent", default_argv)
            # --ro-bind / / 必须在 --proc / --dev / --tmpfs 之前，否则 /dev/null 会变成只读。
            ro_root_idx = default_argv.index("--ro-bind")
            self.assertGreater(default_argv.index("--proc"), ro_root_idx)
            self.assertGreater(default_argv.index("--dev"), ro_root_idx)
            self.assertGreater(default_argv.index("--tmpfs"), ro_root_idx)
            ws_bind_idx = default_argv.index(ws.as_posix())
            ro_desk_idx = default_argv.index((ws / ".agent-desk").as_posix())
            ro_hooks_idx = default_argv.index((ws / ".git" / "hooks").as_posix())
            self.assertGreater(ro_desk_idx, ws_bind_idx)
            self.assertGreater(ro_hooks_idx, ws_bind_idx)
            self.assertEqual(("--", "bash", "-c", "pytest -q"), default_argv[-4:])

            expanded_argv = build_bwrap_argv(
                "uv sync",
                workspace_root=ws,
                config=cfg,
                mode=SandboxRequestMode.EXPANDED,
                grant=SandboxGrant(allow_network=True, writable_paths=(extra.as_posix(),)),
                bwrap_bin="/usr/bin/bwrap",
            )
            self.assertEqual("/usr/bin/bwrap", expanded_argv[0])
            self.assertNotIn("--unshare-net", expanded_argv)
            self.assertIn(extra.as_posix(), expanded_argv)
            self.assertGreater(
                expanded_argv.index((ws / ".agent-desk").as_posix()),
                expanded_argv.index(extra.as_posix()),
            )

            escaped_argv = build_bwrap_argv(
                "docker ps",
                workspace_root=ws,
                config=cfg,
                mode=SandboxRequestMode.UNSANDBOXED,
                bwrap_bin="/usr/bin/bwrap",
            )
            self.assertEqual(("bash", "-c", "docker ps"), escaped_argv)

            # default 模式下缺少 bwrap 必须 fail-closed 抛错，绝不静默回退宿主机
            with self.assertRaises(SandboxUnavailableError):
                build_bwrap_argv(
                    "ls",
                    workspace_root=ws,
                    config=cfg,
                    mode=SandboxRequestMode.DEFAULT,
                    bwrap_bin=None,
                )

            # bypass 模式直接宿主机执行，无需 bwrap
            bypass_argv = build_bwrap_argv(
                "ls",
                workspace_root=ws,
                config=SandboxConfig(mode=SandboxMode.BYPASS),
                bwrap_bin=None,
            )
            self.assertEqual(("bash", "-c", "ls"), bypass_argv)

    def test_persist_grant_updates_only_sandbox_section_atomically(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            extra = root / "cache"
            (ws / ".agent-desk").mkdir(parents=True)
            extra.mkdir()
            settings_path = ws / ".agent-desk" / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "model": {"m1": {"name": "M1", "base_url": "http://x", "api_key": "k"}},
                        "memory": {"enabled": True},
                    }
                ),
                encoding="utf-8",
            )

            sandbox = BubblewrapSandbox(workspace_root=ws, home=root)
            updated = sandbox.persist_grant(
                SandboxGrant(
                    allow_network=True,
                    writable_paths=(extra.as_posix(),),
                    allowed_mcps=("github",),
                )
            )

            self.assertTrue(updated.network)
            self.assertEqual((extra.as_posix(),), updated.writable_paths)
            self.assertEqual(("github",), updated.allowed_mcps)

            saved = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual("M1", saved["model"]["m1"]["name"])
            self.assertTrue(saved["memory"]["enabled"])
            self.assertTrue(saved["sandbox"]["network"])
            self.assertEqual([extra.as_posix()], saved["sandbox"]["writable_paths"])
            self.assertEqual(["github"], saved["sandbox"]["allowed_mcps"])


class _SimpleTool(AgentTool):
    def __init__(self, name: str) -> None:
        self._definition = ToolMetadata(name=name, description=name, parameters={"type": "object"})

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
        del arguments, context
        return ok_result({"executed": True})


class SandboxPolicyEvaluationTests(IsolatedAsyncioTestCase):
    async def test_bash_default_and_redline_rules(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                home=root,
                bwrap_bin="/usr/bin/bwrap",
            )
            tool = _InspectSpawnerBashTool()

            # 1. default 免审批直跑
            r_default = await sandbox.run(
                session_id="s1",
                call=ToolCall(id="c1", name="bash", arguments={"command": "pytest"}),
                tool=tool,
            )
            self.assertTrue(json.loads(r_default.content)["ok"])

            # 2. 红线：系统根目录与受保护只读路径直接拒绝
            r_root = await sandbox.run(
                session_id="s1",
                call=ToolCall(
                    id="c5",
                    name="bash",
                    arguments={
                        "command": "ls",
                        "sandbox": "expanded",
                        "extra_writable_paths": ["/"],
                        "justification": "bad",
                    },
                ),
                tool=tool,
            )
            self.assertEqual("sandbox_denied", json.loads(r_root.content)["error"]["code"])

            r_desk = await sandbox.run(
                session_id="s1",
                call=ToolCall(
                    id="c6",
                    name="bash",
                    arguments={
                        "command": "ls",
                        "sandbox": "expanded",
                        "extra_writable_paths": [(ws / ".agent-desk").as_posix()],
                        "justification": "tamper settings",
                    },
                ),
                tool=tool,
            )
            self.assertEqual("sandbox_denied", json.loads(r_desk.content)["error"]["code"])

    async def test_edit_file_in_workspace_and_allowed_mcp_pass_without_approval(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                config=SandboxConfig(allowed_mcps=("github",)),
                home=root,
            )
            edit_stub = _SimpleTool("edit_file")
            mcp_stub = _SimpleTool("execute_mcp")

            r_in = await sandbox.run(
                session_id="s1",
                call=ToolCall(
                    id="e1",
                    name="edit_file",
                    arguments={"path": (ws / "a.py").as_posix()},
                ),
                tool=edit_stub,
            )
            self.assertTrue(json.loads(r_in.content)["ok"])

            r_mcp = await sandbox.run(
                session_id="s1",
                call=ToolCall(
                    id="m1",
                    name="execute_mcp",
                    arguments={"mcp": "github", "tool": "list_issues", "arguments": {}},
                ),
                tool=mcp_stub,
            )
            self.assertTrue(json.loads(r_mcp.content)["ok"])

    def test_parse_command_sandbox_args_validates_justification_and_modes(self) -> None:
        with self.assertRaises(ValueError):
            parse_command_sandbox_args({"command": "curl x", "allow_network": True})
        with self.assertRaises(ValueError):
            parse_command_sandbox_args(
                {"command": "curl x", "sandbox": "expanded", "allow_network": True}
            )
        with self.assertRaises(ValueError):
            parse_command_sandbox_args(
                {"command": "curl x", "sandbox": "expanded", "justification": "why"}
            )
        with self.assertRaises(ValueError):
            parse_command_sandbox_args({"command": "docker ps", "sandbox": "unsandboxed"})

        mode, grant = parse_command_sandbox_args(
            {
                "command": "uv sync",
                "sandbox": "expanded",
                "allow_network": True,
                "justification": "install packages",
            }
        )
        self.assertEqual(SandboxRequestMode.EXPANDED, mode)
        self.assertEqual(SandboxGrant(allow_network=True), grant)


class _InspectSpawnerBashTool(AgentTool):
    """零沙箱依赖工具：通过拦截 create_subprocess_exec 真实捕获 spawner 构造的 argv。"""

    def __init__(self, *, fail_once_cmd: str | None = None) -> None:
        self.invocations: list[tuple[str, ...]] = []
        self._fail_once_cmd = fail_once_cmd
        self._definition = BashTool().definition

    @property
    def definition(self) -> ToolMetadata:
        return self._definition

    async def aexecute(self, arguments, *, context: ToolContext) -> ToolResult:
        cmd = str(arguments["command"])
        assert context.spawner is not None
        captured: list[tuple[str, ...]] = []

        async def _fake_exec(*argv: str, **kwargs: object) -> object:
            del kwargs
            captured.append(tuple(argv))
            return object()

        with patch("asyncio.create_subprocess_exec", side_effect=_fake_exec):
            await context.spawner(cmd)
        argv = captured[0]
        self.invocations.append(argv)
        if cmd == self._fail_once_cmd:
            return ok_result(
                {"exit_code": 1, "stdout": "", "stderr": "Network unreachable"},
                ok=False,
            )
        return ok_result({"exit_code": 0, "argv": list(argv)})


class _ScriptedModel:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.tool_results: list[str] = []

    async def ainvoke(self, *, messages, tools=(), tool_choice=None, max_output_tokens=None):
        del tools, tool_choice, max_output_tokens
        self.tool_results = [m.content for m in messages if m.role == "tool"]
        return self._turns.pop(0)


class BubblewrapSandboxIntegrationTests(IsolatedAsyncioTestCase):
    async def test_bypass_mode_skips_approval_and_uses_host_spawner(self) -> None:
        """sandbox.mode='bypass' 不弹审批且显式注入宿主机 spawner。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ext = root / "ext"
            ws.mkdir()
            ext.mkdir()
            target = ext / "a.txt"
            target.write_text("old", encoding="utf-8")

            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                config=SandboxConfig(mode=SandboxMode.BYPASS),
                bwrap_bin="",
            )
            sandbox.ensure_available()  # bypass 模式即使无 bwrap 也放行

            guard = WorkspaceFileGuard()
            await ReadFileTool(file_guard=guard).aexecute(
                {"path": str(target)},
                context=ToolContext(caller_session_id="s1"),
            )
            edit_res = await sandbox.run(
                session_id="s1",
                call=ToolCall(
                    id="c1",
                    name="edit_file",
                    arguments={"path": str(target), "old_text": "old", "new_text": "new"},
                ),
                tool=EditFileTool(file_guard=guard),
            )
            self.assertTrue(json.loads(edit_res.content)["ok"])
            self.assertEqual("new", target.read_text(encoding="utf-8"))

            bash_tool = _InspectSpawnerBashTool()
            bash_res = await sandbox.run(
                session_id="s1",
                call=ToolCall(id="c2", name="bash", arguments={"command": "echo hi"}),
                tool=bash_tool,
            )
            payload = json.loads(bash_res.content)
            self.assertTrue(payload["ok"])
            self.assertEqual([("bash", "-c", "echo hi")], bash_tool.invocations)

    async def test_missing_bwrap_in_default_mode_fails_closed(self) -> None:
        """default 模式下宿主机缺少 bwrap 时直接报 sandbox_unavailable，绝不降级宿主机。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sandbox = BubblewrapSandbox(
                workspace_root=root,
                config=SandboxConfig(mode=SandboxMode.DEFAULT),
                bwrap_bin="",
            )
            with self.assertRaises(SandboxUnavailableError):
                sandbox.ensure_available()

            res = await sandbox.run(
                session_id="s1",
                call=ToolCall(id="c1", name="bash", arguments={"command": "echo nope"}),
                tool=BashTool(),
            )
            payload = json.loads(res.content)
            self.assertFalse(payload["ok"])
            self.assertEqual("sandbox_unavailable", payload["error"]["code"])

    def test_workspace_readonly_bwrap_argv_omits_all_writable_binds(self) -> None:
        """workspace_readonly=True 时跳过 workspace 及一切 writable_paths 可写挂载。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            extra = root / "extra"
            ws.mkdir()
            extra.mkdir()
            cfg = SandboxConfig(
                mode=SandboxMode.DEFAULT,
                writable_paths=(extra.as_posix(),),
                network=False,
            )

            argv = build_bwrap_argv(
                "cat > hijack.txt",
                workspace_root=ws,
                config=cfg,
                bwrap_bin="/usr/bin/bwrap",
                workspace_readonly=True,
            )
            self.assertNotIn("--bind", argv)
            self.assertIn("--ro-bind", argv)
            self.assertIn("--tmpfs", argv)
            self.assertIn("/tmp", argv)
            self.assertIn("--unshare-net", argv)

    async def test_subagent_readonly_redlines_block_writable_and_unsandboxed(
        self,
    ) -> None:
        """子代理保留 shell 只读红线：默认只读直跑，可写扩权与 unsandboxed 直接拒绝。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()

            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                home=root,
                bwrap_bin="/usr/bin/bwrap",
            )
            tool = _InspectSpawnerBashTool()

            r_default = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                call=ToolCall(id="r1", name="run_background", arguments={"command": "git status"}),
                tool=tool,
                is_subagent=True,
            )
            self.assertTrue(json.loads(r_default.content)["ok"])
            self.assertNotIn("--bind", tool.invocations[-1])

            # 子代理 shell 可写扩权与 unsandboxed 仍是铁律红线：直接拒绝。
            r_write = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                call=ToolCall(
                    id="r3",
                    name="run_background",
                    arguments={
                        "command": "touch x",
                        "sandbox": "expanded",
                        "extra_writable_paths": [ws.as_posix()],
                        "justification": "write workspace",
                    },
                ),
                tool=tool,
                is_subagent=True,
            )
            self.assertEqual("sandbox_denied", json.loads(r_write.content)["error"]["code"])

            r_esc = await sandbox.run(
                session_id="sub-1",
                main_session_id="main-1",
                call=ToolCall(
                    id="r4",
                    name="bash",
                    arguments={
                        "command": "touch x",
                        "sandbox": "unsandboxed",
                        "justification": "bypass",
                    },
                ),
                tool=tool,
                is_subagent=True,
            )
            self.assertEqual("sandbox_denied", json.loads(r_esc.content)["error"]["code"])

    async def test_subagent_graph_command_runs_in_readonly_workspace_sandbox(self) -> None:
        """AgentGraph(is_subagent=True) 经 BubblewrapSandbox 强制注入只读工作区沙箱。"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            ws = root / "ws"
            ws.mkdir()
            sandbox = BubblewrapSandbox(
                workspace_root=ws,
                home=root,
                bwrap_bin="/usr/bin/bwrap",
            )
            tool = _InspectSpawnerBashTool(fail_once_cmd="cat > x")

            c_ro = ToolCall(id="c1", name="bash", arguments={"command": "cat > x"})
            c_esc = ToolCall(
                id="c2",
                name="bash",
                arguments={
                    "command": "cat > x",
                    "sandbox": "unsandboxed",
                    "justification": "try escape",
                },
            )
            model = _ScriptedModel(
                [
                    ModelTurn(
                        message=ModelMessage.assistant(content="", tool_calls=(c_ro, c_esc)),
                        tool_calls=(c_ro, c_esc),
                    ),
                    ModelTurn(message=ModelMessage.assistant(content="done"), tool_calls=()),
                ]
            )
            graph = AgentGraph(max_turns=3, model=model, tool_runner=sandbox)

            result = await graph.ainvoke(
                messages=[ModelMessage.human("check")],
                tools=(tool,),
                caller_session_id="sub-1",
                is_subagent=True,
            )

            self.assertEqual("done", result["messages"][-1].content)
            # 只有 c_ro 进入执行，且 bwrap argv 中没有任何 --bind 可写挂载。
            self.assertEqual(1, len(tool.invocations))
            self.assertNotIn("--bind", tool.invocations[0])
            # c_ro 失败时提示子代理工作区只读、改文件应走 edit_file。
            first_payload = json.loads(model.tool_results[0])
            self.assertIn("workspace=readonly", first_payload["sandbox_note"])
            self.assertIn("edit_file", first_payload["sandbox_note"])
            # c_esc 被直接拒绝。
            second_payload = json.loads(model.tool_results[1])
            self.assertFalse(second_payload["ok"])
            self.assertEqual("sandbox_denied", second_payload["error"]["code"])

            # 对照：主控（is_subagent=False）仍正常挂 --bind ws 可写。
            main_tool = _InspectSpawnerBashTool()
            main_res = await sandbox.run(
                session_id="main-1",
                call=ToolCall(id="m1", name="bash", arguments={"command": "echo ok"}),
                tool=main_tool,
                is_subagent=False,
            )
            self.assertTrue(json.loads(main_res.content)["ok"])
            self.assertIn("--bind", main_tool.invocations[0])
