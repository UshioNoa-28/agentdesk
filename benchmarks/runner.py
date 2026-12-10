"""基于独立子进程 JSON-RPC 的 Headless Eval Runner（与 ``agent/`` 内核彻底解耦）。

设计原则：
1. **零内核导入**：本模块不导入任何 ``agent.*`` 内部类，把 AgentDesk 当作黑盒进程通过
   ``python -m agent --rpc``（JSON-RPC 2.0 over stdio）驱动；
2. **进程级故障与环境隔离**：每道题拉起独立子进程，工作目录为单题临时仓库，
   ``DATABASE_URL`` / ``SESSION_LOCK_DIR`` / ``HOME`` 全部隔离；即使某题 OOM 或崩溃，
   也不会拖死主评测调度器；
3. **非交互防卡死**：通过 RPC 事件流实时记录 ``trace.jsonl``，收到 ``permission_request``
   或 ``ask_user_request`` 立即经 RPC 回复，超过 ``wall_time`` 先发 ``agent/cancel``
   再清理子进程；
4. **零密钥泄露**：仅从本机 ``.agent-desk/settings.json`` 读取 ``model`` 段写入临时隔离目录，
   任何落盘日志与结果文件均不含 ``api_key``。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmarks.rpc_client import RpcCallError, StdioRpcClient
from benchmarks.schema import (
    EvalBudget,
    EvalRecord,
    EvalTask,
    current_git_revision,
    redacted_config_hash,
    sha256_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_NON_INTERACTIVE_ASK_REPLY = (
    "Non-interactive evaluation mode: no human user is available. "
    "Make the best engineering decision from the repository and task prompt, "
    "verify your changes with tests, and finish the fix."
)

_IGNORED_UNTRACKED_PARTS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".hypothesis",
        ".agent-desk",
        ".venv",
        ".tox",
        ".nox",
        "_build",
        "build",
        "dist",
        "node_modules",
    }
)

_IGNORED_UNTRACKED_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".so",
    ".pickle",
    ".pkl",
    ".doctree",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".whl",
    ".mo",
    ".db",
    ".sqlite",
    ".sqlite3",
)

_MAX_UNTRACKED_PATCH_BYTES = 256 * 1024

_STDERR_LLM_INVOKE_RE = re.compile(
    r"Async LLM invoke completed:.*?\belapsed_ms=(?P<elapsed>[0-9.]+)"
    r"(?:.*?\busage=input=(?P<in>\d+),output=(?P<out>\d+),total=(?P<total>\d+))?"
)


@dataclass(slots=True)
class TaskRunArtifacts:
    """单题运行后的结构化记录与产物路径。"""

    record: EvalRecord
    patch: str
    final_answer: str
    task_dir: Path
    trace_path: Path
    patch_path: Path
    result_path: Path
    stderr_path: Path


def load_model_section(source_root: Path | None = None) -> dict[str, Any]:
    """从工作区或用户主目录的 ``.agent-desk/settings.json`` 提取 ``model`` 段。"""

    roots = [
        (source_root or REPO_ROOT).expanduser().resolve(strict=False),
        Path.home().resolve(),
    ]
    merged: dict[str, Any] = {}
    for root in roots:
        path = root / ".agent-desk" / "settings.json"
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        section = raw.get("model") if isinstance(raw, dict) else None
        if isinstance(section, dict):
            for model_id, entry in section.items():
                merged.setdefault(str(model_id), entry)
    if not merged:
        raise ValueError(
            "No 'model' configuration found in .agent-desk/settings.json. "
            "Configure at least one model before running evaluations."
        )
    return merged


def _build_eval_settings_doc(
    *,
    model_section: Mapping[str, Any],
    budget: EvalBudget,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "sandbox": {
            "mode": budget.sandbox_mode,
            "network": budget.sandbox_network,
            "writable_paths": [],
            "readonly_paths": [".agent-desk", ".git/hooks"],
            "allowed_mcps": [],
        },
        "model": dict(model_section),
        "memory": {"enabled": False},
    }
    if budget.extra_hooks:
        doc["hooks"] = dict(budget.extra_hooks)
    return doc


def _copy_workspace(source: Path, dest: Path) -> None:
    ignored = shutil.ignore_patterns(
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".agent-desk",
        "*.pyc",
    )
    shutil.copytree(source, dest, ignore=ignored)


def _ensure_git_baseline(repo_dir: Path) -> None:
    """若工作区还不是 git 仓库，初始化基线提交以便稳定提取 ``git diff``。"""

    if (repo_dir / ".git").exists():
        return
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "eval-baseline",
        "GIT_AUTHOR_EMAIL": "eval@local",
        "GIT_COMMITTER_NAME": "eval-baseline",
        "GIT_COMMITTER_EMAIL": "eval@local",
    }
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-q", "-m", "eval baseline", "--allow-empty"],
        cwd=repo_dir,
        check=True,
        env=env,
    )


def _should_skip_untracked_file(repo_dir: Path, rel: str) -> bool:
    parts = Path(rel).parts
    if any(
        part in _IGNORED_UNTRACKED_PARTS
        or part.endswith(".egg-info")
        or part.startswith(".tmp")
        for part in parts
    ):
        return True
    lower = rel.lower()
    if lower.endswith(_IGNORED_UNTRACKED_SUFFIXES):
        return True
    full_path = repo_dir / rel
    try:
        if full_path.is_symlink() or not full_path.is_file():
            return True
        if full_path.stat().st_size > _MAX_UNTRACKED_PATCH_BYTES:
            return True
        with full_path.open("rb") as handle:
            head = handle.read(8192)
        if b"\x00" in head:
            return True
    except OSError:
        return True
    return False


def extract_git_patch(repo_dir: Path) -> str:
    """提取工作区相对基线的完整 unified diff（含合理的新增文本源码，跳过二进制与缓存垃圾）。"""

    if not (repo_dir / ".git").exists():
        return ""
    raw_untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=repo_dir,
        text=True,
        errors="replace",
    )
    untracked = [entry for entry in raw_untracked.split("\0") if entry]
    for rel in untracked:
        if _should_skip_untracked_file(repo_dir, rel):
            continue
        subprocess.run(["git", "add", "-N", "--", rel], cwd=repo_dir, check=False)
    return subprocess.check_output(
        ["git", "diff", "--no-color", "HEAD"],
        cwd=repo_dir,
        text=True,
        errors="replace",
    )


def count_patch_lines(patch: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in patch.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def _normalize_diff_path(raw: str) -> str | None:
    path = raw.split("\t", 1)[0].strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        path = path[1:-1]
    if not path or path == "/dev/null":
        return None
    if path.startswith(("a/", "b/")):
        path = path[2:]
    return path or None


def extract_patch_files(patch: str) -> list[str]:
    """从 unified diff 中提取被修改、新增或删除的相对文件路径列表（去重排序）。"""

    files: set[str] = set()
    in_hunk = False
    pending_old: str | None = None
    pending_header_b: str | None = None
    saw_plus_for_block = False

    def _flush() -> None:
        if not saw_plus_for_block:
            if pending_old:
                files.add(pending_old)
            elif pending_header_b:
                files.add(pending_header_b)

    for line in patch.splitlines():
        if line.startswith("diff --git "):
            _flush()
            in_hunk = False
            pending_old = None
            saw_plus_for_block = False
            parts = line.split(" ")
            pending_header_b = _normalize_diff_path(parts[-1]) if len(parts) >= 4 else None
            continue
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk:
            continue
        if line.startswith("--- "):
            pending_old = _normalize_diff_path(line[4:])
            continue
        if line.startswith("+++ "):
            saw_plus_for_block = True
            new_path = _normalize_diff_path(line[4:])
            if new_path:
                files.add(new_path)
            elif pending_old:
                files.add(pending_old)
    _flush()
    return sorted(files)


def compute_file_localization(
    golden_files: Sequence[str],
    patch_files: Sequence[str],
) -> tuple[float, float, bool]:
    """对比 golden patch 文件集合与实际改动文件集合，返回 (recall, precision, exact)。"""

    golden_set = {str(p).strip() for p in golden_files if str(p).strip()}
    patch_set = {str(p).strip() for p in patch_files if str(p).strip()}
    if not golden_set:
        return 0.0, 0.0, False
    overlap = len(golden_set & patch_set)
    recall = round(overlap / len(golden_set), 4)
    precision = round(overlap / len(patch_set), 4) if patch_set else 0.0
    exact = golden_set == patch_set
    return recall, precision, exact


def _merged_interval_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    valid = sorted((start, end) for start, end in intervals if end > start)
    if not valid:
        return 0.0
    total = 0.0
    cur_start, cur_end = valid[0]
    for start, end in valid[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def _extract_tool_error(content: str) -> tuple[bool, str | None]:
    """解析工具返回 JSON，判断是否为失败并提取细粒度 ``error.code``（或 ``exit_<code>``）。"""

    raw = content.strip()
    if not raw.startswith("{"):
        return False, None
    try:
        parsed = json.loads(raw)
    except Exception:
        return False, None
    if not isinstance(parsed, dict):
        return False, None

    data_obj = parsed.get("data")
    nested_exit = data_obj.get("exit_code") if isinstance(data_obj, dict) else None
    top_exit = parsed.get("exit_code")

    if parsed.get("ok") is False or parsed.get("status") in ("error", "failed"):
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("code"):
            return True, str(err["code"])
        if isinstance(nested_exit, int) and nested_exit != 0:
            return True, f"exit_{nested_exit}"
        if isinstance(top_exit, int) and top_exit != 0:
            return True, f"exit_{top_exit}"
        fallback = parsed.get("error_code") or parsed.get("code")
        return True, str(fallback) if fallback else "unknown_error"

    if isinstance(top_exit, int) and top_exit != 0:
        return True, f"exit_{top_exit}"
    return False, None


def _build_task_prompt(task: EvalTask, repo_dir: Path) -> str:
    return (
        f"You are solving a software engineering task inside the local repository at:\n"
        f"{repo_dir}\n\n"
        f"Rules:\n"
        f"- All file tools require absolute paths under {repo_dir}.\n"
        f"- Inspect the codebase thoroughly, make the minimal clean fix, and run tests to verify.\n"
        f"- Do not leave temporary debug files behind.\n\n"
        f"Task Description:\n"
        f"{task.prompt.strip()}\n"
    )


def _write_trace_line(fp: Any, event: str, payload: Mapping[str, Any]) -> None:
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **payload,
    }
    fp.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    fp.flush()


async def run_task_async(
    task: EvalTask,
    *,
    run_id: str,
    run_dir: Path,
    budget: EvalBudget | None = None,
    model_id: str | None = None,
    model_section: Mapping[str, Any] | None = None,
    repeat_index: int = 0,
    prepare_repo: Callable[[EvalTask, Path], None] | None = None,
    prepare_runtime: (
        Callable[[EvalTask, Path, Path], AbstractContextManager[Mapping[str, str]]] | None
    ) = None,
    rpc_command: Sequence[str] | None = None,
    extra_env: Mapping[str, str] | None = None,
    post_run_hook: Callable[[Path, EvalRecord], None] | None = None,
) -> TaskRunArtifacts:
    """以独立子进程 JSON-RPC 方式执行一道评估题并落盘轨迹、补丁与指标。"""

    eff_budget = budget or EvalBudget()
    models_cfg = dict(model_section) if model_section is not None else load_model_section()
    settings_doc = _build_eval_settings_doc(model_section=models_cfg, budget=eff_budget)

    safe_task_name = task.task_id.replace("/", "__")
    task_dir = run_dir / safe_task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_dir / "trace.jsonl"
    patch_path = task_dir / "patch.diff"
    result_path = task_dir / "result.json"
    answer_path = task_dir / "final_answer.txt"
    stderr_path = task_dir / "agent_stderr.log"

    record = EvalRecord(
        run_id=run_id,
        dataset=task.dataset,
        task_id=task.task_id,
        repeat_index=repeat_index,
        agent_revision=current_git_revision(REPO_ROOT),
        sandbox_mode=eff_budget.sandbox_mode,
    )

    patch = ""
    final_answer = ""
    started_at: float | None = None
    ask_elapsed = 0.0
    per_tool: dict[str, dict[str, int]] = {}
    tool_error_codes: dict[str, int] = {}
    perm_count = 0
    ask_count = 0
    text_chunks: list[str] = []
    inflight_client_tools: dict[str, float] = {}
    client_tool_intervals: list[tuple[float, float]] = []

    with (
        tempfile.TemporaryDirectory(prefix=f"agentdesk-eval-{safe_task_name[:24]}-") as tmp,
        ExitStack() as runtime_stack,
    ):
        tmp_root = Path(tmp).resolve()
        # 隔离 settings 放在 repo 父目录：既命中配置发现链，又零污染 git 仓库。
        (tmp_root / ".agent-desk").mkdir(parents=True, exist_ok=True)
        (tmp_root / ".agent-desk" / "settings.json").write_text(
            json.dumps(settings_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (tmp_root / ".agent-desk" / "mcp.json").write_text(
            '{"mcpServers": {}}\n',
            encoding="utf-8",
        )

        repo_dir = tmp_root / "repo"
        if prepare_repo is not None:
            prepare_repo(task, repo_dir)
        elif task.repo_source is not None:
            _copy_workspace(task.repo_source, repo_dir)
        else:
            raise ValueError(
                f"EvalTask {task.task_id!r} requires either repo_source or prepare_repo callback"
            )
        _ensure_git_baseline(repo_dir)

        state_dir = tmp_root / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        isolated_home = tmp_root / "home"
        isolated_home.mkdir(parents=True, exist_ok=True)

        child_env = dict(os.environ)
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = (
            f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
        )
        child_env.update(
            {
                "WORKSPACE_ROOT": str(repo_dir),
                "DATABASE_URL": f"sqlite+aiosqlite:///{state_dir / 'agentdesk.db'}",
                "SESSION_LOCK_DIR": str(state_dir / "locks"),
                "MAX_TURNS": str(eff_budget.max_turns),
                "HOME": str(isolated_home),
            }
        )
        if extra_env:
            child_env.update(extra_env)
        if prepare_runtime is not None:
            runtime_env = runtime_stack.enter_context(prepare_runtime(task, repo_dir, tmp_root))
            if runtime_env:
                child_env.update(runtime_env)

        started_at = time.monotonic()

        with trace_path.open("w", encoding="utf-8") as trace_fp:
            _write_trace_line(
                trace_fp,
                "task_start",
                {
                    "task_id": task.task_id,
                    "dataset": task.dataset,
                    "repo_dir": str(repo_dir),
                    "transport": "stdio-jsonrpc",
                    "budget": {
                        "wall_time_seconds": eff_budget.wall_time_seconds,
                        "max_turns": eff_budget.max_turns,
                        "sandbox_mode": eff_budget.sandbox_mode,
                    },
                },
            )

            client: StdioRpcClient | None = None

            def _on_event(payload: dict[str, Any]) -> None:
                nonlocal perm_count, ask_count
                ev_name = str(payload.get("event") or "")
                data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

                if ev_name == "text_delta":
                    content = str(data.get("content") or "")
                    if content:
                        text_chunks.append(content)
                    return

                if ev_name == "tool_call":
                    tname = str(data.get("name") or "tool")
                    call_id = str(data.get("id") or "")
                    if call_id:
                        inflight_client_tools[call_id] = time.monotonic()
                    bucket = per_tool.setdefault(tname, {"calls": 0, "errors": 0})
                    bucket["calls"] += 1
                    _write_trace_line(
                        trace_fp,
                        "tool_call",
                        {
                            "call_id": data.get("id"),
                            "name": tname,
                            "arguments": data.get("arguments") or {},
                        },
                    )
                    return

                if ev_name == "tool_result":
                    tname = str(data.get("name") or "tool")
                    call_id = str(data.get("tool_call_id") or "")
                    started = inflight_client_tools.pop(call_id, None) if call_id else None
                    if started is not None:
                        client_tool_intervals.append((started, time.monotonic()))
                    content = str(data.get("content") or "")
                    is_err, err_code = _extract_tool_error(content)
                    if is_err:
                        bucket = per_tool.setdefault(tname, {"calls": 0, "errors": 0})
                        bucket["errors"] += 1
                        code_key = f"{tname}:{err_code or 'unknown_error'}"
                        tool_error_codes[code_key] = tool_error_codes.get(code_key, 0) + 1
                    _write_trace_line(
                        trace_fp,
                        "tool_result",
                        {
                            "call_id": data.get("tool_call_id"),
                            "name": tname,
                            "is_error": is_err,
                            "error_code": err_code,
                            "content": content[:4000],
                            "truncated": len(content) > 4000,
                        },
                    )
                    return

                if ev_name == "permission_request":
                    perm_count += 1
                    decision = "allow" if eff_budget.permission_policy == "allow" else "reject"
                    _write_trace_line(
                        trace_fp,
                        "permission_request",
                        {
                            "name": data.get("name"),
                            "sandbox_mode": data.get("sandbox_mode"),
                            "reason": data.get("reason"),
                            "auto_decision": decision,
                        },
                    )
                    return

                if ev_name == "ask_user_request":
                    ask_count += 1
                    _write_trace_line(
                        trace_fp,
                        "ask_user_request",
                        {"question": data.get("question"), "options": data.get("options") or []},
                    )
                    return

                if ev_name in (
                    "run_started",
                    "run_completed",
                    "run_suspended",
                    "run_cancelled",
                    "run_error",
                ):
                    _write_trace_line(trace_fp, ev_name, data)

            client = StdioRpcClient(
                command=rpc_command,
                cwd=repo_dir,
                env=child_env,
                stderr_log_path=stderr_path,
                on_event=_on_event,
            )

            metrics_applied = False
            fallback_tool_sec = 0.0
            try:
                startup_started = time.monotonic()
                await client.start()
                init_res = await client.call("initialize", timeout=60.0)
                if model_id:
                    selected = await client.call("model/select", {"model_id": model_id})
                    record.model_id = str(selected.get("model_id") or model_id)
                else:
                    record.model_id = str(init_res.get("model_id") or "")
                record.config_sha256 = redacted_config_hash(
                    settings_doc, model_id=record.model_id
                )

                create_params: dict[str, Any] = {
                    "title": f"eval:{task.task_id}:{repeat_index}",
                    "subscribe": True,
                }
                if eff_budget.allowed_tools is not None:
                    create_params["allowed_tools"] = list(eff_budget.allowed_tools)
                sess_res = await client.call("session/create", create_params)
                session_id = str(sess_res["session_id"])
                record.startup_seconds = round(time.monotonic() - startup_started, 3)

                prompt_text = _build_task_prompt(task, repo_dir)
                ask_started = time.monotonic()
                deadline = ask_started + eff_budget.wall_time_seconds
                try:
                    ask_res = await client.call(
                        "agent/ask",
                        {
                            "session_id": session_id,
                            "question": prompt_text,
                            "sender": "eval_runner",
                        },
                        timeout=eff_budget.wall_time_seconds,
                    )
                    while str(ask_res.get("status") or "") == "suspended":
                        suspend_id = str(ask_res.get("suspend_id") or "")
                        responses: dict[str, dict[str, Any]] = {}
                        for item in ask_res.get("items") or []:
                            if not isinstance(item, dict):
                                continue
                            key = str(item.get("tool_call_id") or item.get("id") or "")
                            if not key:
                                continue
                            if item.get("kind") == "permission":
                                decision = (
                                    "allow" if eff_budget.permission_policy == "allow" else "reject"
                                )
                                responses[key] = {"decision": decision}
                            else:
                                responses[key] = {"answer": _NON_INTERACTIVE_ASK_REPLY}
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Exceeded wall_time budget")
                        ask_res = await client.call(
                            "agent/resume",
                            {
                                "suspend_id": suspend_id,
                                "responses": responses,
                                "sender": "eval_runner",
                            },
                            timeout=remaining,
                        )
                    ask_elapsed = time.monotonic() - ask_started
                    status = str(ask_res.get("status") or "")
                    if status == "answered":
                        final_answer = str(ask_res.get("content") or "")
                        record.execution_status = "completed"
                    else:
                        record.execution_status = "agent_error"
                        record.error_message = f"Unexpected RPC ask status: {status!r}"
                except TimeoutError:
                    ask_elapsed = time.monotonic() - ask_started
                    record.execution_status = "budget_exceeded"
                    record.error_message = (
                        f"Exceeded wall_time budget ({eff_budget.wall_time_seconds:g}s)"
                    )
                    _write_trace_line(
                        trace_fp,
                        "budget_exceeded",
                        {"wall_time_seconds": eff_budget.wall_time_seconds},
                    )
                    with contextlib.suppress(Exception):
                        await client.call(
                            "agent/cancel",
                            {"session_id": session_id, "sender": "eval_runner"},
                            timeout=5.0,
                        )
                except RpcCallError as exc:
                    ask_elapsed = time.monotonic() - ask_started
                    record.execution_status = "agent_error"
                    record.error_message = str(exc)
                    _write_trace_line(trace_fp, "rpc_error", {"error": str(exc), "code": exc.code})

                now_mono = time.monotonic()
                for t_start in inflight_client_tools.values():
                    client_tool_intervals.append((t_start, now_mono))
                inflight_client_tools.clear()
                fallback_tool_sec = _merged_interval_seconds(client_tool_intervals)

                with contextlib.suppress(Exception):
                    metrics = await client.call("session/metrics", timeout=15.0)
                    _apply_rpc_metrics(
                        record,
                        metrics,
                        ask_elapsed=ask_elapsed,
                        fallback_tool_seconds=fallback_tool_sec,
                    )
                    metrics_applied = True
            except Exception as exc:  # noqa: BLE001
                record.execution_status = "infrastructure_error"
                record.error_message = str(exc)
                _write_trace_line(trace_fp, "infrastructure_error", {"error": str(exc)})
            finally:
                with contextlib.suppress(Exception):
                    await client.close()

            if not metrics_applied:
                _recover_metrics_from_stderr(
                    record,
                    stderr_path,
                    ask_elapsed=ask_elapsed,
                    fallback_tool_seconds=fallback_tool_sec,
                )

        patch = extract_git_patch(repo_dir)
        if post_run_hook is not None:
            post_run_hook(repo_dir, record)

    if not final_answer and text_chunks:
        final_answer = "".join(text_chunks)

    added, removed = count_patch_lines(patch)
    patch_files = extract_patch_files(patch)
    record.wall_time_seconds = round(time.monotonic() - started_at, 3) if started_at else 0.0
    record.per_tool_stats = per_tool
    record.tool_error_codes = dict(sorted(tool_error_codes.items()))
    record.tool_calls_total = sum(v["calls"] for v in per_tool.values())
    record.tool_errors_total = sum(v["errors"] for v in per_tool.values())
    record.permission_requests = perm_count
    record.ask_user_requests = ask_count
    record.patch_non_empty = bool(patch.strip())
    record.patch_lines_added = added
    record.patch_lines_removed = removed
    record.patch_sha256 = sha256_text(patch) if patch else ""
    record.patch_files = patch_files

    raw_golden = task.metadata.get("golden_files")
    if isinstance(raw_golden, (list, tuple)) and raw_golden:
        golden_list = sorted({str(p).strip() for p in raw_golden if str(p).strip()})
        if golden_list:
            recall, precision, exact = compute_file_localization(golden_list, patch_files)
            record.golden_files = golden_list
            record.file_localization_recall = recall
            record.file_localization_precision = precision
            record.file_localization_exact = exact

    patch_path.write_text(patch, encoding="utf-8")
    answer_path.write_text(final_answer, encoding="utf-8")
    result_path.write_text(
        json.dumps(record.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return TaskRunArtifacts(
        record=record,
        patch=patch,
        final_answer=final_answer,
        task_dir=task_dir,
        trace_path=trace_path,
        patch_path=patch_path,
        result_path=result_path,
        stderr_path=stderr_path,
    )


def _apply_rpc_metrics(
    record: EvalRecord,
    metrics: Mapping[str, Any],
    *,
    ask_elapsed: float = 0.0,
    fallback_tool_seconds: float = 0.0,
) -> None:
    record.model_calls = int(metrics.get("model_calls") or 0)
    record.subagent_count = int(metrics.get("subagent_count") or 0)
    record.compaction_count = int(metrics.get("compaction_count") or 0)
    record.input_tokens = (
        int(metrics["input_tokens"]) if metrics.get("input_tokens") is not None else None
    )
    record.output_tokens = (
        int(metrics["output_tokens"]) if metrics.get("output_tokens") is not None else None
    )
    record.total_tokens = (
        int(metrics["total_tokens"]) if metrics.get("total_tokens") is not None else None
    )
    record.usage_complete = bool(metrics.get("usage_complete", False))

    llm_wait = float(metrics.get("llm_wait_seconds") or 0.0)
    tool_exec = (
        float(metrics["tool_exec_seconds"])
        if metrics.get("tool_exec_seconds") is not None
        else fallback_tool_seconds
    )
    busy = (
        float(metrics["busy_seconds"])
        if metrics.get("busy_seconds") is not None
        else (llm_wait + tool_exec)
    )
    record.llm_wait_seconds = round(llm_wait, 3)
    record.tool_exec_seconds = round(tool_exec, 3)
    record.framework_overhead_seconds = (
        round(max(0.0, ask_elapsed - busy), 3) if ask_elapsed > 0.0 else 0.0
    )


def _recover_metrics_from_stderr(
    record: EvalRecord,
    stderr_path: Path,
    *,
    ask_elapsed: float = 0.0,
    fallback_tool_seconds: float = 0.0,
) -> None:
    """当 ``session/metrics`` 因超时/取消未返回时，从子进程 stderr 日志补齐调用与 token 统计。"""

    model_calls = 0
    in_total = 0
    out_total = 0
    tok_total = 0
    usage_seen = 0
    llm_wait_ms = 0.0

    if stderr_path.is_file():
        for line in stderr_path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = _STDERR_LLM_INVOKE_RE.search(line)
            if not match:
                continue
            model_calls += 1
            llm_wait_ms += float(match.group("elapsed"))
            if match.group("total") is not None:
                usage_seen += 1
                in_total += int(match.group("in"))
                out_total += int(match.group("out"))
                tok_total += int(match.group("total"))

    llm_wait = llm_wait_ms / 1000.0
    busy = llm_wait + fallback_tool_seconds
    record.model_calls = model_calls
    record.input_tokens = in_total if usage_seen > 0 else None
    record.output_tokens = out_total if usage_seen > 0 else None
    record.total_tokens = tok_total if usage_seen > 0 else None
    record.usage_complete = usage_seen > 0 and usage_seen == model_calls
    record.llm_wait_seconds = round(llm_wait, 3)
    record.tool_exec_seconds = round(fallback_tool_seconds, 3)
    record.framework_overhead_seconds = (
        round(max(0.0, ask_elapsed - busy), 3) if ask_elapsed > 0.0 else 0.0
    )


def run_task(
    task: EvalTask,
    **kwargs: Any,
) -> TaskRunArtifacts:
    """同步包装入口，方便 CLI 脚本逐题调度。"""

    return asyncio.run(run_task_async(task, **kwargs))


__all__ = [
    "TaskRunArtifacts",
    "compute_file_localization",
    "count_patch_lines",
    "extract_git_patch",
    "extract_patch_files",
    "load_model_section",
    "run_task",
    "run_task_async",
]
