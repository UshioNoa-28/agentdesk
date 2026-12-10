"""stdio JSON-RPC 2.0 服务端、独立进程 Eval Runner 与公开基准适配器的离线测试。"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase

from agent.rpc import ERR_INVALID_PARAMS, ERR_METHOD_NOT_FOUND, ERR_PARSE, AgentRpcServer
from benchmarks.analyze import (
    classify_failure,
    compare_runs,
    render_comparison_markdown,
    render_summary_markdown,
    summarize_run,
)
from benchmarks.cli import build_parser
from benchmarks.exercism import (
    grade_exercism_workspace,
    load_exercism_tasks,
    stage_exercism_repo,
)
from benchmarks.pi_runner import run_pi_task_async
from benchmarks.runner import (
    REPO_ROOT,
    _extract_tool_error,
    _recover_metrics_from_stderr,
    compute_file_localization,
    extract_git_patch,
    extract_patch_files,
    run_task_async,
)
from benchmarks.schema import EvalBudget, EvalRecord, EvalTask, redacted_config_hash
from benchmarks.swebench import (
    _render_testbed_shim,
    merge_swebench_report,
    prepare_swebench_repo,
    select_swebench_tasks,
    swebench_docker_image,
)

# 在独立子进程里运行真实 AgentBootstrap + serve_stdio_rpc，仅替换 Model 与 TokenCounter 避免联网。
_FAKE_RPC_SERVER_SCRIPT = """
from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path

from dishka import Provider, Scope, make_async_container, provide

from agent.bootstrap import AgentBootstrap
from agent.container import providers as core_providers
from agent.core.application.ports.model import AgentModelPort
from agent.core.application.ports.model.tokenizer import TokenCounter
from agent.core.domain.model_messages import (
    ModelCallPurpose,
    ModelMessage,
    ModelTurn,
    ModelUsage,
    ToolCall,
)
from agent.core.domain.tools import ToolMetadata
from agent.core.infrastructure.settings import StartupConfig
from agent.rpc import serve_stdio_rpc


class _SimpleTokenCounter(TokenCounter):
    def count_text(self, content: str) -> int:
        return max(1, len(content) // 4) if content else 0

    def truncate_text(self, content: str, max_tokens: int, *, marker: str) -> str:
        limit = max_tokens * 4
        if len(content) <= limit:
            return content
        return content[: max(0, limit - len(marker))] + marker


class _ScriptedModel(AgentModelPort):
    def __init__(self, mode: str, workspace: Path) -> None:
        self._mode = mode
        self._workspace = workspace
        self._step = 0

    async def ainvoke(
        self,
        *,
        messages: Sequence[ModelMessage],
        tools: Sequence[ToolMetadata] = (),
        tool_choice: str | None = None,
        max_output_tokens: int | None = None,
        purpose: ModelCallPurpose = ModelCallPurpose.CHAT,
    ) -> ModelTurn:
        del messages, tools, tool_choice, max_output_tokens, purpose
        if self._mode == "slow":
            await asyncio.sleep(5.0)
            return ModelTurn(
                message=ModelMessage.assistant(content="Too late."),
                tool_calls=(),
                usage=ModelUsage(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        self._step += 1
        if self._step == 1:
            call = ToolCall(
                id="c-ask",
                name="ask_user",
                arguments={
                    "question": "Should add handle ints only?",
                    "options": ["ints only", "any numbers"],
                },
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
                usage=ModelUsage(input_tokens=100, output_tokens=20, total_tokens=120),
            )
        if self._step == 2:
            call = ToolCall(
                id="c-read",
                name="read_file",
                arguments={"path": str(self._workspace / "two_sum.py")},
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
                usage=ModelUsage(input_tokens=120, output_tokens=15, total_tokens=135),
            )
        if self._step == 3:
            call = ToolCall(
                id="c-edit",
                name="edit_file",
                arguments={
                    "path": str(self._workspace / "two_sum.py"),
                    "old_text": "return a - b",
                    "new_text": "return a + b",
                },
            )
            return ModelTurn(
                message=ModelMessage.assistant(content="", tool_calls=(call,)),
                tool_calls=(call,),
                usage=ModelUsage(input_tokens=150, output_tokens=30, total_tokens=180),
            )
        return ModelTurn(
            message=ModelMessage.assistant(content="Fixed add() via RPC."),
            tool_calls=(),
            usage=ModelUsage(input_tokens=200, output_tokens=25, total_tokens=225),
        )


class _OverrideProvider(Provider):
    def __init__(self, model: AgentModelPort) -> None:
        super().__init__()
        self._model = model

    @provide(scope=Scope.APP)
    def provide_agent_model(self) -> AgentModelPort:
        return self._model

    @provide(scope=Scope.APP)
    def provide_token_counter(self) -> TokenCounter:
        return _SimpleTokenCounter()


async def _main() -> None:
    cfg = StartupConfig.load()
    mode = os.environ.get("TEST_RPC_MODE", "fix")
    boot = AgentBootstrap.__new__(AgentBootstrap)
    boot.config = cfg
    boot.container = make_async_container(
        *core_providers(cfg),
        _OverrideProvider(_ScriptedModel(mode, cfg.runtime.workspace_start)),
    )
    await serve_stdio_rpc(bootstrap=boot)


asyncio.run(_main())
"""


def _make_fake_exercism_cache(root: Path) -> tuple[Path, Path]:
    ex_dir = root / "exercises" / "practice" / "two-sum"
    (ex_dir / ".docs").mkdir(parents=True)
    (ex_dir / ".meta").mkdir(parents=True)
    (ex_dir / ".docs" / "instructions.md").write_text(
        "Implement `add(a, b)` returning `a + b`.\n", encoding="utf-8"
    )
    (ex_dir / ".meta" / "example.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
    )
    (ex_dir / "two_sum.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8"
    )
    (ex_dir / "two_sum_test.py").write_text(
        "from two_sum import add\n\n"
        "def test_add_positive():\n    assert add(2, 3) == 5\n\n"
        "def test_add_zero():\n    assert add(0, 7) == 7\n",
        encoding="utf-8",
    )
    return root, ex_dir


class SubprocessRpcRunnerIntegrationTests(IsolatedAsyncioTestCase):
    async def test_subprocess_rpc_executes_edit_handles_ask_user_and_grades_pass(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir, ex_dir = _make_fake_exercism_cache(root / "exercism")
            rpc_script = root / "fake_rpc_server.py"
            rpc_script.write_text(_FAKE_RPC_SERVER_SCRIPT, encoding="utf-8")

            tasks = load_exercism_tasks(cache_dir=cache_dir, slugs=["two-sum"], show_tests=False)
            self.assertEqual(1, len(tasks))
            task = tasks[0]

            def _grade(repo_dir: Path, rec: EvalRecord) -> None:
                self.assertFalse((repo_dir / ".agent-desk").exists())
                self.assertFalse((repo_dir / ".meta").exists())
                self.assertFalse((repo_dir / "two_sum_test.py").exists())
                g = grade_exercism_workspace(repo_dir, ex_dir)
                rec.grading_status = g.grading_status
                rec.success = rec.execution_status == "completed" and g.grading_status == "passed"

            secret_models = {
                "fake-model": {
                    "name": "Fake",
                    "base_url": "https://example.invalid/v1",
                    "api_key": "sk-SUPER-SECRET-NEVER-LEAK",
                    "context_window": 128_000,
                    "max_output_tokens": 4_096,
                }
            }
            art = await run_task_async(
                task,
                run_id="rpc-r1",
                run_dir=root / "runs" / "rpc-r1",
                budget=EvalBudget(
                    wall_time_seconds=30.0,
                    max_turns=8,
                    sandbox_mode="bypass",
                ),
                model_id="fake-model",
                model_section=secret_models,
                prepare_repo=stage_exercism_repo,
                rpc_command=[sys.executable, "-u", str(rpc_script)],
                extra_env={"TEST_RPC_MODE": "fix"},
                post_run_hook=_grade,
            )

            rec = art.record
            self.assertEqual("completed", rec.execution_status)
            self.assertEqual("passed", rec.grading_status)
            self.assertTrue(rec.success)
            self.assertEqual("fake-model", rec.model_id)
            self.assertEqual(4, rec.model_calls)
            self.assertEqual(570, rec.input_tokens)
            self.assertEqual(90, rec.output_tokens)
            self.assertTrue(rec.usage_complete)
            self.assertEqual(1, rec.ask_user_requests)
            self.assertEqual(3, rec.tool_calls_total)
            self.assertEqual(0, rec.tool_errors_total)
            self.assertEqual({}, rec.tool_error_codes)
            self.assertGreater(rec.startup_seconds, 0.0)
            self.assertGreaterEqual(rec.llm_wait_seconds, 0.0)
            self.assertGreaterEqual(rec.tool_exec_seconds, 0.0)
            self.assertGreaterEqual(rec.framework_overhead_seconds, 0.0)
            self.assertTrue(rec.patch_non_empty)
            self.assertEqual(["two_sum.py"], rec.patch_files)
            self.assertIn("+    return a + b", art.patch)
            self.assertIn("Fixed add() via RPC.", art.final_answer)
            self.assertTrue(art.stderr_path.is_file())

            for artifact_file in (art.trace_path, art.result_path, art.patch_path, art.stderr_path):
                self.assertNotIn("sk-SUPER-SECRET-NEVER-LEAK", artifact_file.read_text("utf-8"))

    async def test_subprocess_rpc_wall_time_budget_exceeded_cancels_cleanly(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "repo_src"
            src.mkdir()
            (src / "a.py").write_text("x = 1\n", encoding="utf-8")
            rpc_script = root / "fake_rpc_server.py"
            rpc_script.write_text(_FAKE_RPC_SERVER_SCRIPT, encoding="utf-8")

            art = await run_task_async(
                EvalTask(task_id="slow-1", dataset="unit", prompt="fix x", repo_source=src),
                run_id="rpc-timeout",
                run_dir=root / "runs" / "rpc-timeout",
                budget=EvalBudget(wall_time_seconds=0.35, max_turns=4, sandbox_mode="bypass"),
                model_id="fake-model",
                model_section={
                    "fake-model": {
                        "name": "Fake",
                        "base_url": "https://example.invalid/v1",
                        "api_key": "sk-test",
                    }
                },
                rpc_command=[sys.executable, "-u", str(rpc_script)],
                extra_env={"TEST_RPC_MODE": "slow"},
            )

            self.assertEqual("budget_exceeded", art.record.execution_status)
            self.assertFalse(art.record.success)
            self.assertGreater(art.record.startup_seconds, 0.0)
            self.assertGreater(art.record.llm_wait_seconds, 0.0)

    async def test_rpc_server_protocol_error_codes(self) -> None:
        sent: list[dict[str, object]] = []
        server = AgentRpcServer(
            bootstrap=None,  # type: ignore[arg-type]
            write_line=lambda line: sent.append(json.loads(line)),
        )
        server.handle_raw_line("{not-json")
        server.handle_raw_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "no/such"}))
        server.handle_raw_line(
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "agent/ask", "params": {}})
        )
        # 等待后台 dispatch 任务完成
        if server._inflight:
            import asyncio

            await asyncio.gather(*list(server._inflight))

        codes = {msg.get("id"): msg["error"]["code"] for msg in sent}  # type: ignore[index]
        self.assertEqual(ERR_PARSE, codes[None])
        self.assertEqual(ERR_METHOD_NOT_FOUND, codes[1])
        self.assertEqual(ERR_INVALID_PARAMS, codes[2])


class BenchmarkDecouplingAndAdaptersTests(TestCase):
    def test_benchmarks_package_has_zero_imports_from_agent(self) -> None:
        """硬性架构边界守护：benchmarks/ 只能经 RPC 调用运行时，禁止直接 import agent.*。"""

        violations: list[str] = []
        for py_file in sorted((REPO_ROOT / "benchmarks").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "agent" or alias.name.startswith("agent."):
                            violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "agent" or mod.startswith("agent."):
                        violations.append(f"{py_file.name}:{node.lineno} from {mod}")
        self.assertEqual([], violations)

    def test_exercism_staging_hides_meta_and_grader_distinguishes_stub_vs_fix(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir, ex_dir = _make_fake_exercism_cache(root / "exercism")
            task = load_exercism_tasks(cache_dir=cache_dir, slugs=["two-sum"], show_tests=False)[0]

            staged = root / "work"
            stage_exercism_repo(task, staged)
            self.assertTrue((staged / "two_sum.py").is_file())
            self.assertFalse((staged / "two_sum_test.py").exists())
            self.assertFalse((staged / ".meta").exists())

            g_fail = grade_exercism_workspace(staged, ex_dir)
            self.assertEqual("failed", g_fail.grading_status)
            self.assertGreater(g_fail.failed_tests, 0)

            (staged / "two_sum.py").write_text(
                "def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8"
            )
            g_pass = grade_exercism_workspace(staged, ex_dir)
            self.assertEqual("passed", g_pass.grading_status)
            self.assertEqual(2, g_pass.passed_tests)
            self.assertEqual(0, g_pass.failed_tests)

    def test_swebench_selection_repo_checkout_and_report_merge(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin = root / "origin_repo"
            origin.mkdir()
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@t",
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@t",
            }
            subprocess.run(["git", "init", "-q"], cwd=origin, check=True, env=git_env)
            (origin / "lib.py").write_text("VAL = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=origin, check=True, env=git_env)
            subprocess.run(["git", "commit", "-q", "-m", "v1"], cwd=origin, check=True, env=git_env)
            c1 = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=origin, text=True
            ).strip()
            (origin / "lib.py").write_text("VAL = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=origin, check=True, env=git_env)
            subprocess.run(["git", "commit", "-q", "-m", "v2"], cwd=origin, check=True, env=git_env)

            cache_file = root / "swebench.jsonl"
            row = {
                "instance_id": "psf__requests-1001",
                "repo": "psf/requests",
                "base_commit": c1,
                "problem_statement": "Fix VAL to 3.",
                "version": "2.0",
            }
            cache_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

            tasks = select_swebench_tasks(cache_file=cache_file, limit=5)
            self.assertEqual(["psf__requests-1001"], [t.task_id for t in tasks])
            local_task = EvalTask(
                task_id=tasks[0].task_id,
                dataset=tasks[0].dataset,
                prompt=tasks[0].prompt,
                repo_url=str(origin),
                base_commit=c1,
                metadata=tasks[0].metadata,
            )
            dest = root / "checked_out"
            prepare_swebench_repo(local_task, dest, mirror_dir=root / "mirrors")
            self.assertEqual("VAL = 1\n", (dest / "lib.py").read_text("utf-8"))

            run_dir = root / "run_sw"
            run_dir.mkdir()
            rec = EvalRecord(
                run_id="sw1",
                dataset="swebench-verified",
                task_id="psf__requests-1001",
                execution_status="completed",
                grading_status="not_run",
                patch_non_empty=True,
            )
            (run_dir / "results.jsonl").write_text(json.dumps(rec.to_dict()) + "\n", "utf-8")
            report_file = root / "swebench_report.json"
            report_file.write_text(
                json.dumps({"resolved_ids": ["psf__requests-1001"], "unresolved_ids": []}),
                encoding="utf-8",
            )
            updated = merge_swebench_report(run_dir, report_file)
            self.assertTrue(updated[0].success)
            self.assertEqual("passed", updated[0].grading_status)

    def test_failure_taxonomy_summary_and_ablation_comparison(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            r0 = root / "v0"
            r1 = root / "v1"
            r0.mkdir()
            r1.mkdir()

            t_nover = r0 / "t2"
            t_nover.mkdir()
            (t_nover / "trace.jsonl").write_text(
                json.dumps({"event": "tool_call", "name": "edit_file"}) + "\n",
                encoding="utf-8",
            )

            v0_records = [
                EvalRecord(
                    run_id="v0",
                    dataset="exercism",
                    task_id="t1",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="failed",
                    success=False,
                    patch_non_empty=False,
                    wall_time_seconds=10.0,
                    model_calls=3,
                ),
                EvalRecord(
                    run_id="v0",
                    dataset="exercism",
                    task_id="t2",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="failed",
                    success=False,
                    patch_non_empty=True,
                    wall_time_seconds=12.0,
                    model_calls=4,
                    per_tool_stats={"edit_file": {"calls": 1, "errors": 0}},
                ),
                EvalRecord(
                    run_id="v0",
                    dataset="exercism",
                    task_id="t3",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="passed",
                    success=True,
                    patch_non_empty=True,
                    wall_time_seconds=8.0,
                    model_calls=2,
                    per_tool_stats={"edit_file": {"calls": 1, "errors": 0}},
                ),
            ]
            (r0 / "results.jsonl").write_text(
                "\n".join(json.dumps(r.to_dict()) for r in v0_records) + "\n",
                encoding="utf-8",
            )

            v1_records = [
                EvalRecord(
                    run_id="v1",
                    dataset="exercism",
                    task_id="t1",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="passed",
                    success=True,
                    patch_non_empty=True,
                    wall_time_seconds=9.0,
                    model_calls=3,
                ),
                EvalRecord(
                    run_id="v1",
                    dataset="exercism",
                    task_id="t2",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="passed",
                    success=True,
                    patch_non_empty=True,
                    wall_time_seconds=11.0,
                    model_calls=4,
                ),
                EvalRecord(
                    run_id="v1",
                    dataset="exercism",
                    task_id="t3",
                    model_id="m1",
                    execution_status="completed",
                    grading_status="passed",
                    success=True,
                    patch_non_empty=True,
                    wall_time_seconds=7.0,
                    model_calls=2,
                ),
            ]
            (r1 / "results.jsonl").write_text(
                "\n".join(json.dumps(r.to_dict()) for r in v1_records) + "\n",
                encoding="utf-8",
            )

            self.assertEqual("empty_patch", classify_failure(v0_records[0], r0))
            self.assertEqual("no_verification", classify_failure(v0_records[1], r0))

            s0 = summarize_run(r0)
            self.assertEqual(1, s0.passed_tasks)
            self.assertEqual({"empty_patch": 1, "no_verification": 1}, s0.failure_categories)
            md0 = render_summary_markdown(s0)
            self.assertIn("Failure Taxonomy", md0)
            self.assertIn("no_verification", md0)

            comp = compare_runs(r0, r1)
            self.assertEqual(["t1", "t2"], comp.newly_fixed)
            self.assertEqual([], comp.regressed)
            md_comp = render_comparison_markdown(comp)
            self.assertIn("+66.7 pp", md_comp)

    def test_config_hash_redacts_api_key_and_cli_subcommands_parse(self) -> None:
        h1 = redacted_config_hash(
            {"model": {"m": {"name": "M", "api_key": "secret-1"}}, "sandbox": {"mode": "default"}},
            model_id="m",
        )
        h2 = redacted_config_hash(
            {"model": {"m": {"name": "M", "api_key": "secret-2"}}, "sandbox": {"mode": "default"}},
            model_id="m",
        )
        self.assertEqual(h1, h2)

        parser = build_parser()
        args = parser.parse_args(["run-exercism", "--limit", "5", "--show-tests"])
        self.assertEqual("run-exercism", args.command)
        self.assertEqual(5, args.limit)
        self.assertTrue(args.show_tests)

        args_sw = parser.parse_args(["run-swebench", "--limit", "10", "--repos", "psf/requests"])
        self.assertEqual("run-swebench", args_sw.command)
        self.assertEqual("psf/requests", args_sw.repos)
        self.assertEqual(100, args_sw.max_turns)
        self.assertEqual(600.0, args_sw.wall_time)
        self.assertFalse(args_sw.no_docker_testbed)

        args_sw_nodocker = parser.parse_args(
            ["run-swebench", "--no-docker-testbed", "--agent", "pi"]
        )
        self.assertTrue(args_sw_nodocker.no_docker_testbed)
        self.assertEqual("pi", args_sw_nodocker.agent)

        self.assertEqual(
            "docker.io/swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-8269:latest",
            swebench_docker_image("sphinx-doc__sphinx-8269"),
        )
        shim = _render_testbed_shim(
            repo_dir=Path("/tmp/demo/repo"),
            container_name="cid-1",
            tool_name="pytest",
            uid=1000,
            gid=1000,
        )
        self.assertIn("docker exec -i -u \"1000:1000\"", shim)
        self.assertIn("/opt/miniconda3/envs/testbed/bin/pytest", shim)

        args_pull = parser.parse_args(
            [
                "pull-swebench",
                "--dataset",
                "MariusHobbhahn/swe-bench-verified-mini",
                "--max-rows",
                "50",
            ]
        )
        self.assertEqual("pull-swebench", args_pull.command)
        self.assertEqual("MariusHobbhahn/swe-bench-verified-mini", args_pull.dataset)
        self.assertEqual(50, args_pull.max_rows)

    def test_patch_file_extraction_localization_and_error_codes(self) -> None:
        sample_diff = (
            "diff --git a/pkg/mod.py b/pkg/mod.py\n"
            "index 111..222 100644\n"
            "--- a/pkg/mod.py\n"
            "+++ b/pkg/mod.py\n"
            "@@ -1,2 +1,3 @@\n"
            " x = 1\n"
            "+++ not a header line inside hunk\n"
            "--- also not a header\n"
            "diff --git a/pkg/old.py b/pkg/old.py\n"
            "deleted file mode 100644\n"
            "--- a/pkg/old.py\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-bye\n"
            "diff --git a/pkg/new.py b/pkg/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/pkg/new.py\n"
            "@@ -0,0 +1 @@\n"
            "+hi\n"
        )
        self.assertEqual(
            ["pkg/mod.py", "pkg/new.py", "pkg/old.py"],
            extract_patch_files(sample_diff),
        )
        self.assertEqual([], extract_patch_files(""))

        self.assertEqual(
            (1.0, 1.0, True),
            compute_file_localization(["a.py", "b.py"], ["b.py", "a.py"]),
        )
        self.assertEqual(
            (0.5, 0.5, False),
            compute_file_localization(["a.py", "b.py"], ["a.py", "c.py"]),
        )
        self.assertEqual(
            (0.0, 0.0, False),
            compute_file_localization(["a.py"], []),
        )

        self.assertEqual(
            (True, "file_not_read"),
            _extract_tool_error(json.dumps({"ok": False, "error": {"code": "file_not_read"}})),
        )
        self.assertEqual(
            (True, "exit_2"),
            _extract_tool_error(json.dumps({"ok": False, "data": {"exit_code": 2}})),
        )
        self.assertEqual(
            (False, None),
            _extract_tool_error(json.dumps({"ok": True, "data": {"exit_code": 0}})),
        )

    def test_swebench_golden_files_zero_leakage_and_analyze_new_metrics(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_file = root / "mini.jsonl"
            row = {
                "instance_id": "psf__requests-9999",
                "repo": "psf/requests",
                "base_commit": "abc123",
                "problem_statement": "Header parsing crashes on empty value.",
                "hints_text": "SECRET_HINT_SHOULD_NOT_LEAK",
                "patch": (
                    "diff --git a/requests/models.py b/requests/models.py\n"
                    "--- a/requests/models.py\n"
                    "+++ b/requests/models.py\n"
                    "@@ -1 +1 @@\n-old\n+new\n"
                ),
                "version": "2.31",
            }
            cache_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

            tasks = select_swebench_tasks(cache_file=cache_file, limit=5)
            self.assertEqual(1, len(tasks))
            self.assertEqual(["requests/models.py"], tasks[0].metadata["golden_files"])
            self.assertNotIn("SECRET_HINT_SHOULD_NOT_LEAK", tasks[0].prompt)
            self.assertNotIn("requests/models.py", tasks[0].prompt)

            r_dir = root / "run_metrics"
            r_dir.mkdir()
            recs = [
                EvalRecord(
                    run_id="m1",
                    dataset="swebench-verified",
                    task_id="t1",
                    model_id="demo",
                    execution_status="completed",
                    grading_status="passed",
                    success=True,
                    wall_time_seconds=20.0,
                    startup_seconds=1.2,
                    llm_wait_seconds=15.0,
                    tool_exec_seconds=3.0,
                    framework_overhead_seconds=0.8,
                    model_calls=5,
                    input_tokens=4000,
                    output_tokens=1000,
                    total_tokens=5000,
                    tool_calls_total=6,
                    tool_errors_total=1,
                    per_tool_stats={"edit_file": {"calls": 2, "errors": 1}},
                    tool_error_codes={"edit_file:file_not_read": 1},
                    patch_non_empty=True,
                    patch_lines_added=4,
                    patch_lines_removed=2,
                    golden_files=["a.py"],
                    patch_files=["a.py"],
                    file_localization_recall=1.0,
                    file_localization_precision=1.0,
                    file_localization_exact=True,
                ),
                EvalRecord(
                    run_id="m1",
                    dataset="swebench-verified",
                    task_id="t2",
                    model_id="demo",
                    execution_status="completed",
                    grading_status="failed",
                    success=False,
                    wall_time_seconds=30.0,
                    startup_seconds=1.4,
                    llm_wait_seconds=24.0,
                    tool_exec_seconds=3.6,
                    framework_overhead_seconds=1.0,
                    model_calls=7,
                    input_tokens=8000,
                    output_tokens=2000,
                    total_tokens=10000,
                    tool_calls_total=8,
                    tool_errors_total=2,
                    per_tool_stats={"bash": {"calls": 4, "errors": 2}},
                    tool_error_codes={"bash:exit_1": 2},
                    patch_non_empty=True,
                    patch_lines_added=6,
                    patch_lines_removed=4,
                    golden_files=["b.py", "c.py"],
                    patch_files=["b.py"],
                    file_localization_recall=0.5,
                    file_localization_precision=1.0,
                    file_localization_exact=False,
                ),
            ]
            (r_dir / "results.jsonl").write_text(
                "\n".join(json.dumps(r.to_dict()) for r in recs) + "\n",
                encoding="utf-8",
            )
            summary = summarize_run(r_dir)
            self.assertEqual(15000, summary.total_tokens)
            self.assertEqual(7500.0, summary.avg_tokens_per_task)
            self.assertEqual(15000.0, summary.tokens_per_solved)
            self.assertEqual(1.3, summary.avg_startup_seconds)
            self.assertEqual(19.5, summary.avg_llm_wait_seconds)
            self.assertEqual(3.3, summary.avg_tool_exec_seconds)
            self.assertEqual(0.9, summary.avg_framework_overhead_seconds)
            self.assertEqual(0.75, summary.avg_file_localization_recall)
            self.assertEqual(1.0, summary.avg_file_localization_precision)
            self.assertEqual(0.5, summary.file_localization_exact_rate)
            self.assertEqual(
                {"bash:exit_1": 2, "edit_file:file_not_read": 1},
                summary.tool_error_codes,
            )

            md = render_summary_markdown(summary)
            self.assertIn("Latency Breakdown", md)
            self.assertIn("15,000`/solved", md)
            self.assertIn("File Localization", md)
            self.assertIn("Tool Error Codes", md)
            self.assertIn("edit_file:file_not_read", md)


class PiRpcRunnerIntegrationTests(IsolatedAsyncioTestCase):
    async def test_pi_rpc_runner_collects_isomorphic_metrics_and_redacts_secrets(self) -> None:
        fake_pi = """
import json, os, sys, time
from pathlib import Path

def emit(obj):
    print(json.dumps(obj), flush=True)

mode = os.environ.get("FAKE_PI_MODE", "ok")
for raw in sys.stdin:
    req = json.loads(raw)
    rtype = req.get("type")
    if rtype == "get_state":
        emit({"id": req["id"], "type": "response", "command": "get_state", "success": True})
    elif rtype == "prompt":
        emit({
            "id": req["id"], "type": "response", "command": "prompt",
            "success": True, "data": {"disposition": "started"},
        })
        if mode == "max_turns":
            for _ in range(3):
                emit({"type": "turn_start"})
            emit({"type": "agent_settled", "aborted": True})
            continue
        emit({"type": "turn_start"})
        time.sleep(0.02)
        emit({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "editing"}],
                "usage": {
                    "input": 100, "cacheRead": 50, "cacheWrite": 0,
                    "output": 20, "totalTokens": 170,
                },
                "stopReason": "toolUse",
            },
        })
        emit({
            "type": "tool_execution_start", "toolCallId": "tc1",
            "toolName": "edit", "args": {"path": "two_sum.py"},
        })
        Path("two_sum.py").write_text("def add(a, b):\\n    return a + b\\n", encoding="utf-8")
        time.sleep(0.02)
        emit({
            "type": "tool_execution_end", "toolCallId": "tc1", "toolName": "edit",
            "isError": False, "durationMs": 20,
            "result": {"content": [{"type": "text", "text": "ok"}]},
        })
        emit({
            "type": "tool_execution_start", "toolCallId": "tc2",
            "toolName": "bash", "args": {"command": "pytest"},
        })
        emit({
            "type": "tool_execution_end", "toolCallId": "tc2", "toolName": "bash",
            "isError": True, "durationMs": 10,
            "result": {
                "content": [{"type": "text", "text": "Command exited with code 1"}],
                "details": {"exitCode": 1},
            },
        })
        emit({"type": "turn_start"})
        emit({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Fixed via pi."}],
                "usage": {
                    "input": 200, "cacheRead": 0, "cacheWrite": 0,
                    "output": 30, "totalTokens": 230,
                },
                "stopReason": "stop",
            },
        })
        emit({"type": "agent_settled", "aborted": False})
"""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "repo"
            src.mkdir()
            (src / "two_sum.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            script = root / "fake_pi.py"
            script.write_text(fake_pi, encoding="utf-8")

            models = {
                "demo-m": {
                    "name": "Demo Model",
                    "base_url": "https://example.invalid/v1",
                    "api_key": "sk-PI-SECRET-NEVER-LEAK",
                }
            }
            task = EvalTask(
                task_id="demo__task-1",
                dataset="swebench-verified",
                prompt="Fix add()",
                repo_source=src,
                metadata={"golden_files": ["two_sum.py"]},
            )
            art = await run_pi_task_async(
                task,
                run_id="pi-r1",
                run_dir=root / "runs" / "pi-r1",
                budget=EvalBudget(wall_time_seconds=30.0, max_turns=10, sandbox_mode="bypass"),
                model_id="demo-m",
                model_section=models,
                pi_command=[sys.executable, "-u", str(script)],
            )
            rec = art.record
            self.assertEqual("completed", rec.execution_status)
            self.assertEqual(2, rec.model_calls)
            self.assertEqual(350, rec.input_tokens)
            self.assertEqual(50, rec.output_tokens)
            self.assertEqual(400, rec.total_tokens)
            self.assertTrue(rec.usage_complete)
            self.assertEqual(2, rec.tool_calls_total)
            self.assertEqual(1, rec.tool_errors_total)
            self.assertEqual({"bash:exit_1": 1}, rec.tool_error_codes)
            self.assertGreater(rec.startup_seconds, 0.0)
            self.assertGreater(rec.llm_wait_seconds, 0.0)
            self.assertGreater(rec.tool_exec_seconds, 0.0)
            self.assertEqual(["two_sum.py"], rec.patch_files)
            self.assertEqual(1.0, rec.file_localization_recall)
            self.assertEqual(1.0, rec.file_localization_precision)
            self.assertTrue(rec.file_localization_exact)
            self.assertEqual("Fixed via pi.", art.final_answer)
            for p in (art.trace_path, art.result_path, art.patch_path, art.stderr_path):
                self.assertNotIn("sk-PI-SECRET-NEVER-LEAK", p.read_text("utf-8"))

            art_lim = await run_pi_task_async(
                task,
                run_id="pi-r2",
                run_dir=root / "runs" / "pi-r2",
                budget=EvalBudget(wall_time_seconds=30.0, max_turns=2, sandbox_mode="bypass"),
                model_id="demo-m",
                model_section=models,
                pi_command=[sys.executable, "-u", str(script)],
                extra_env={"FAKE_PI_MODE": "max_turns"},
            )
            self.assertEqual("budget_exceeded", art_lim.record.execution_status)
            self.assertIn("max turns", art_lim.record.error_message or "")


class EvalHarnessP0HardeningTests(TestCase):
    def test_extract_git_patch_skips_binary_build_and_tmp_artifacts(self) -> None:
        with TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "t",
                "GIT_AUTHOR_EMAIL": "t@local",
                "GIT_COMMITTER_NAME": "t",
                "GIT_COMMITTER_EMAIL": "t@local",
            }
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True, env=env)

            # 合法源码修改 + 合法新增源码
            (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
            (repo / "helper.py").write_text("y = 3\n", encoding="utf-8")
            # 应被跳过的垃圾文件：二进制 blob、_build 目录、.tmpdl 目录、.pickle
            (repo / "raw.dat").write_bytes(b"abc\x00def")
            (repo / "_repro" / "_build").mkdir(parents=True)
            (repo / "_repro" / "_build" / "env.pickle").write_bytes(b"\x80\x04pickle")
            (repo / ".tmpdl").mkdir()
            (repo / ".tmpdl" / "README.txt").write_text("downloaded", encoding="utf-8")

            patch_text = extract_git_patch(repo)
            files = extract_patch_files(patch_text)
            self.assertEqual(["app.py", "helper.py"], files)
            self.assertNotIn("Binary files", patch_text)

    def test_recover_metrics_from_stderr_parses_llm_usage_and_timing(self) -> None:
        with TemporaryDirectory() as tmp:
            stderr = Path(tmp) / "agent_stderr.log"
            stderr.write_text(
                "INFO chat_model: Async LLM invoke completed: api=chat_completions "
                "model=m purpose=chat elapsed_ms=1500.6 usage=input=100,output=20,total=120\n"
                "INFO chat_model: Async LLM invoke completed: api=chat_completions "
                "model=m purpose=chat elapsed_ms=2500.0 usage=input=200,output=30,total=230\n",
                encoding="utf-8",
            )
            rec = EvalRecord(run_id="r", dataset="d", task_id="t")
            _recover_metrics_from_stderr(
                rec,
                stderr,
                ask_elapsed=10.0,
                fallback_tool_seconds=4.5,
            )
            self.assertEqual(2, rec.model_calls)
            self.assertEqual(300, rec.input_tokens)
            self.assertEqual(50, rec.output_tokens)
            self.assertEqual(350, rec.total_tokens)
            self.assertTrue(rec.usage_complete)
            self.assertEqual(4.001, rec.llm_wait_seconds)
            self.assertEqual(4.5, rec.tool_exec_seconds)
            self.assertEqual(1.499, rec.framework_overhead_seconds)
