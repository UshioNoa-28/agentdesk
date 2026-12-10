"""基于 ``pi --mode rpc`` 的 Headless Eval Runner（与 AgentDesk Runner 100% 同构指标）。

设计原则：
1. **严格对齐预算**：通过 ``--no-extensions -e max_turns_guard.mjs`` 在 ``turn_start`` 同步锁死
   ``max_turns``，外层用同一套 ``wall_time_seconds`` 超时发 ``abort`` 兜底；
2. **完全干净隔离**：独立 ``PI_CODING_AGENT_DIR``、``HOME``、``--no-session --no-mcp
   --no-skills --no-context-files --no-prompt-templates --no-themes --offline --no-approve``；
3. **零密钥落盘**：``models.json`` 仅写 ``"apiKey": "$PI_EVAL_API_KEY"``，密钥只通过子进程环境变量
   传递，落盘轨迹与结果文件均做去密处理；
4. **完全同构指标**：复用同一套官方 Docker ``testbed``、``extract_git_patch``、
   ``compute_file_localization`` 与单调时钟区间合并算法，产出与 AgentDesk 字节级同构的
   ``EvalRecord``，可直接交给 ``benchmarks analyze <agentdesk_run> <pi_run>`` 做并排对比。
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
from pathlib import Path
from typing import Any

from benchmarks.runner import (
    TaskRunArtifacts,
    _build_task_prompt,
    _copy_workspace,
    _ensure_git_baseline,
    _merged_interval_seconds,
    _write_trace_line,
    compute_file_localization,
    count_patch_lines,
    extract_git_patch,
    extract_patch_files,
    load_model_section,
)
from benchmarks.schema import (
    EvalBudget,
    EvalRecord,
    EvalTask,
    sha256_text,
)

_PI_MAX_TURNS_GUARD_JS = """export default function (pi) {
  const maxTurns = Number.parseInt(process.env.PI_EVAL_MAX_TURNS || "100", 10);
  let turns = 0;
  pi.on("turn_start", async (_event, ctx) => {
    turns += 1;
    if (maxTurns > 0 && turns > maxTurns) {
      ctx.abort();
    }
  });
}
"""

_EXIT_CODE_RE = re.compile(r"(?:exited with code|exit code|status)\s+(-?\d+)", re.IGNORECASE)
_CACHED_PI_VERSION: str | None = None


def detect_pi_version(pi_bin: str = "pi") -> str:
    """获取本机 ``pi`` 版本号用于写入 ``agent_revision``。"""

    global _CACHED_PI_VERSION
    if _CACHED_PI_VERSION is not None:
        return _CACHED_PI_VERSION
    try:
        out = subprocess.check_output(
            [pi_bin, "--version"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        ).strip()
        ver = out.splitlines()[-1].strip() if out else "unknown"
        _CACHED_PI_VERSION = f"pi-{ver}"
    except Exception:
        _CACHED_PI_VERSION = "pi-unknown"
    return _CACHED_PI_VERSION


def _extract_pi_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _classify_pi_tool_error(tool_name: str, result: Any) -> str:
    """从 pi ``tool_execution_end`` 的错误结果提取细粒度错误码。"""

    text = ""
    if isinstance(result, dict):
        text = _extract_pi_content_text(result.get("content"))
        details = result.get("details")
        if isinstance(details, dict):
            code = details.get("exitCode") or details.get("exit_code")
            if isinstance(code, int) and code != 0:
                return f"exit_{code}"
    elif isinstance(result, str):
        text = result

    low = text.lower()
    if "timed out" in low or "timeout" in low:
        return "timeout"
    match = _EXIT_CODE_RE.search(text)
    if match:
        return f"exit_{match.group(1)}"
    if "not found" in low or "enoent" in low or "no such file" in low:
        return "not_found"
    if tool_name == "edit" and ("could not find" in low or "unique" in low or "mismatch" in low):
        return "edit_match_failed"
    return "tool_error"


def _build_pi_models_doc(
    *,
    model_id: str,
    model_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """将 ``.agent-desk/settings.json`` 中的单个模型配置翻译为 pi ``models.json``（不含密钥）。"""

    raw_api = str(model_cfg.get("api_type") or "").lower()
    pi_api = "openai-responses" if "response" in raw_api else "openai-completions"
    base_url = str(model_cfg.get("base_url") or "").strip()
    if not base_url:
        raise ValueError(f"Model {model_id!r} missing 'base_url' in settings.json")

    return {
        "providers": {
            "eval-custom": {
                "baseUrl": base_url,
                "api": pi_api,
                "apiKey": "$PI_EVAL_API_KEY",
                "models": [
                    {
                        "id": model_id,
                        "name": str(model_cfg.get("name") or model_id),
                        "contextWindow": int(model_cfg.get("context_window") or 128_000),
                        "maxTokens": int(model_cfg.get("max_output_tokens") or 16_384),
                    }
                ],
            }
        }
    }


def _build_pi_rpc_command(
    *,
    pi_bin: str,
    guard_script: Path,
    model_id: str,
) -> list[str]:
    return [
        pi_bin,
        "--mode",
        "rpc",
        "--no-session",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-context-files",
        "--no-prompt-templates",
        "--no-themes",
        "--offline",
        "--no-approve",
        "-e",
        str(guard_script),
        "--provider",
        "eval-custom",
        "--model",
        model_id,
    ]


async def _send_jsonl(proc: asyncio.subprocess.Process, payload: Mapping[str, Any]) -> None:
    if proc.stdin is None:
        raise RuntimeError("pi RPC stdin is closed")
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    proc.stdin.write(raw)
    await proc.stdin.drain()


async def run_pi_task_async(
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
    pi_command: Sequence[str] | None = None,
    pi_bin: str = "pi",
    extra_env: Mapping[str, str] | None = None,
    post_run_hook: Callable[[Path, EvalRecord], None] | None = None,
) -> TaskRunArtifacts:
    """以独立子进程 ``pi --mode rpc`` 执行一道评估题并落盘同构轨迹、补丁与指标。"""

    eff_budget = budget or EvalBudget()
    models_cfg = dict(model_section) if model_section is not None else load_model_section()
    chosen_model_id = (model_id or next(iter(models_cfg.keys()))).strip()
    if chosen_model_id not in models_cfg or not isinstance(models_cfg[chosen_model_id], Mapping):
        raise ValueError(f"Model {chosen_model_id!r} not found in model configuration")
    model_cfg = models_cfg[chosen_model_id]
    api_key = str(model_cfg.get("api_key") or "").strip()

    models_doc = _build_pi_models_doc(model_id=chosen_model_id, model_cfg=model_cfg)
    redacted_blob = json.dumps(
        {
            "agent": "pi",
            "model_id": chosen_model_id,
            "models_doc": models_doc,
            "max_turns": eff_budget.max_turns,
        },
        sort_keys=True,
        ensure_ascii=False,
    )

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
        agent_revision=detect_pi_version(pi_bin) if pi_command is None else "pi-custom",
        config_sha256=sha256_text(redacted_blob),
        model_id=chosen_model_id,
        sandbox_mode="bypass",
    )

    patch = ""
    final_answer = ""
    started_at: float | None = None
    ask_elapsed = 0.0
    per_tool: dict[str, dict[str, int]] = {}
    tool_error_codes: dict[str, int] = {}
    llm_intervals: list[tuple[float, float]] = []
    tool_intervals: list[tuple[float, float]] = []
    active_llm_start: float | None = None
    inflight_tools: dict[str, float] = {}
    turns_started = 0
    model_calls = 0
    compaction_count = 0
    in_tokens = 0
    out_tokens = 0
    tot_tokens = 0
    usage_seen = 0
    last_error_message: str | None = None

    with (
        tempfile.TemporaryDirectory(prefix=f"pi-eval-{safe_task_name[:24]}-") as tmp,
        ExitStack() as runtime_stack,
    ):
        tmp_root = Path(tmp).resolve()
        pi_agent_dir = tmp_root / "pi_agent"
        pi_agent_dir.mkdir(parents=True, exist_ok=True)
        (pi_agent_dir / "models.json").write_text(
            json.dumps(models_doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        guard_script = pi_agent_dir / "max_turns_guard.mjs"
        guard_script.write_text(_PI_MAX_TURNS_GUARD_JS, encoding="utf-8")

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

        isolated_home = tmp_root / "home"
        isolated_home.mkdir(parents=True, exist_ok=True)

        child_env = dict(os.environ)
        child_env.update(
            {
                "HOME": str(isolated_home),
                "PI_CODING_AGENT_DIR": str(pi_agent_dir),
                "PI_EVAL_MAX_TURNS": str(eff_budget.max_turns),
                "PI_OFFLINE": "1",
            }
        )
        if api_key:
            child_env["PI_EVAL_API_KEY"] = api_key
        if extra_env:
            child_env.update(extra_env)
        if prepare_runtime is not None:
            runtime_env = runtime_stack.enter_context(prepare_runtime(task, repo_dir, tmp_root))
            if runtime_env:
                child_env.update(runtime_env)

        cmd = (
            list(pi_command)
            if pi_command is not None
            else _build_pi_rpc_command(
                pi_bin=shutil.which(pi_bin) or pi_bin,
                guard_script=guard_script,
                model_id=chosen_model_id,
            )
        )

        started_at = time.monotonic()

        with trace_path.open("w", encoding="utf-8") as trace_fp:
            _write_trace_line(
                trace_fp,
                "task_start",
                {
                    "task_id": task.task_id,
                    "dataset": task.dataset,
                    "repo_dir": str(repo_dir),
                    "transport": "pi-rpc",
                    "budget": {
                        "wall_time_seconds": eff_budget.wall_time_seconds,
                        "max_turns": eff_budget.max_turns,
                        "sandbox_mode": "bypass",
                    },
                },
            )

            stderr_fp = stderr_path.open("wb")
            proc: asyncio.subprocess.Process | None = None
            try:
                startup_started = time.monotonic()
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=stderr_fp,
                    cwd=str(repo_dir),
                    env=child_env,
                    limit=16 * 1024 * 1024,
                )
                assert proc.stdout is not None

                await _send_jsonl(proc, {"id": "init-1", "type": "get_state"})

                async def _read_json_line(timeout: float) -> dict[str, Any] | None:
                    assert proc is not None and proc.stdout is not None
                    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
                    if not raw:
                        return None
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        return {}
                    parsed = json.loads(line)
                    return parsed if isinstance(parsed, dict) else {}

                # Wait for get_state response
                init_deadline = time.monotonic() + 60.0
                while True:
                    rem = init_deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError("Timed out waiting for pi RPC get_state")
                    msg = await _read_json_line(rem)
                    if msg is None:
                        raise RuntimeError("pi RPC process exited during startup")
                    if msg.get("type") == "response" and msg.get("id") == "init-1":
                        if not msg.get("success", False):
                            raise RuntimeError(
                                f"pi get_state failed: {msg.get('error') or 'unknown'}"
                            )
                        break

                record.startup_seconds = round(time.monotonic() - startup_started, 3)

                prompt_text = _build_task_prompt(task, repo_dir)
                ask_started = time.monotonic()
                _write_trace_line(trace_fp, "run_started", {"agent": "pi"})
                await _send_jsonl(
                    proc,
                    {"id": "prompt-1", "type": "prompt", "message": prompt_text},
                )

                deadline = ask_started + eff_budget.wall_time_seconds
                timed_out = False
                settled = False
                aborted_by_pi = False

                while not settled:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        timed_out = True
                        break
                    try:
                        msg = await _read_json_line(rem)
                    except TimeoutError:
                        timed_out = True
                        break

                    if msg is None:
                        break
                    if not msg:
                        continue

                    mtype = str(msg.get("type") or "")

                    if mtype == "response" and msg.get("id") == "prompt-1":
                        if not msg.get("success", False):
                            last_error_message = str(msg.get("error") or "pi prompt failed")
                            settled = True
                        else:
                            data = msg.get("data")
                            if isinstance(data, dict) and data.get("disposition") == "handled":
                                settled = True
                        continue

                    if mtype == "turn_start":
                        turns_started += 1
                        active_llm_start = time.monotonic()
                        continue

                    if mtype == "message_end":
                        inner = msg.get("message")
                        if isinstance(inner, dict) and inner.get("role") == "assistant":
                            now_m = time.monotonic()
                            if active_llm_start is not None:
                                llm_intervals.append((active_llm_start, now_m))
                                active_llm_start = None
                            model_calls += 1
                            usage = inner.get("usage")
                            if isinstance(usage, dict):
                                u_in = (
                                    int(usage.get("input") or 0)
                                    + int(usage.get("cacheRead") or 0)
                                    + int(usage.get("cacheWrite") or 0)
                                )
                                u_out = int(usage.get("output") or 0)
                                u_tot = int(usage.get("totalTokens") or 0) or (u_in + u_out)
                                if u_tot > 0 or u_in > 0 or u_out > 0:
                                    usage_seen += 1
                                    in_tokens += u_in
                                    out_tokens += u_out
                                    tot_tokens += u_tot
                            text = _extract_pi_content_text(inner.get("content"))
                            if text.strip():
                                final_answer = text
                            if inner.get("stopReason") == "error":
                                err_msg = inner.get("errorMessage") or "assistant error"
                                last_error_message = str(err_msg)
                        continue

                    if mtype == "tool_execution_start":
                        call_id = str(msg.get("toolCallId") or "")
                        tname = str(msg.get("toolName") or "tool")
                        if call_id:
                            inflight_tools[call_id] = time.monotonic()
                        bucket = per_tool.setdefault(tname, {"calls": 0, "errors": 0})
                        bucket["calls"] += 1
                        _write_trace_line(
                            trace_fp,
                            "tool_call",
                            {
                                "call_id": call_id,
                                "name": tname,
                                "arguments": msg.get("args") or {},
                            },
                        )
                        continue

                    if mtype == "tool_execution_end":
                        call_id = str(msg.get("toolCallId") or "")
                        tname = str(msg.get("toolName") or "tool")
                        now_m = time.monotonic()
                        started_t = inflight_tools.pop(call_id, None) if call_id else None
                        if started_t is not None:
                            tool_intervals.append((started_t, now_m))
                        elif isinstance(msg.get("durationMs"), (int, float)):
                            dur = max(0.0, float(msg["durationMs"]) / 1000.0)
                            tool_intervals.append((now_m - dur, now_m))

                        is_err = bool(msg.get("isError", False))
                        res_obj = msg.get("result")
                        err_code: str | None = None
                        if is_err:
                            bucket = per_tool.setdefault(tname, {"calls": 0, "errors": 0})
                            bucket["errors"] += 1
                            err_code = _classify_pi_tool_error(tname, res_obj)
                            code_key = f"{tname}:{err_code}"
                            tool_error_codes[code_key] = tool_error_codes.get(code_key, 0) + 1

                        res_text = (
                            _extract_pi_content_text(res_obj.get("content"))
                            if isinstance(res_obj, dict)
                            else str(res_obj or "")
                        )
                        _write_trace_line(
                            trace_fp,
                            "tool_result",
                            {
                                "call_id": call_id,
                                "name": tname,
                                "is_error": is_err,
                                "error_code": err_code,
                                "content": res_text[:4000],
                                "truncated": len(res_text) > 4000,
                            },
                        )
                        continue

                    if mtype == "compaction_end":
                        if not msg.get("aborted") and msg.get("result") is not None:
                            compaction_count += 1
                        continue

                    if mtype == "agent_settled":
                        aborted_by_pi = bool(msg.get("aborted", False))
                        settled = True
                        _write_trace_line(
                            trace_fp,
                            "run_cancelled" if aborted_by_pi else "run_completed",
                            {"aborted": aborted_by_pi},
                        )
                        continue

                ask_elapsed = time.monotonic() - ask_started

                now_end = time.monotonic()
                if active_llm_start is not None:
                    llm_intervals.append((active_llm_start, now_end))
                    active_llm_start = None
                for t_start in inflight_tools.values():
                    tool_intervals.append((t_start, now_end))
                inflight_tools.clear()

                if timed_out:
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
                        await _send_jsonl(proc, {"id": "abort-1", "type": "abort"})
                        await asyncio.wait_for(proc.stdout.readline(), timeout=3.0)
                elif aborted_by_pi and turns_started > eff_budget.max_turns:
                    record.execution_status = "budget_exceeded"
                    record.error_message = f"Agent exceeded max turns: {eff_budget.max_turns}"
                    _write_trace_line(
                        trace_fp,
                        "budget_exceeded",
                        {"max_turns": eff_budget.max_turns, "turns_started": turns_started},
                    )
                elif last_error_message and (aborted_by_pi or not settled or model_calls == 0):
                    record.execution_status = "agent_error"
                    record.error_message = last_error_message
                elif not settled:
                    record.execution_status = "agent_error"
                    record.error_message = "pi RPC stream ended before agent_settled"
                else:
                    record.execution_status = "completed"

            except Exception as exc:  # noqa: BLE001
                record.execution_status = "infrastructure_error"
                record.error_message = str(exc)
                _write_trace_line(trace_fp, "infrastructure_error", {"error": str(exc)})
            finally:
                if proc is not None:
                    with contextlib.suppress(Exception):
                        if proc.stdin is not None and not proc.stdin.is_closing():
                            proc.stdin.close()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    if proc.returncode is None:
                        with contextlib.suppress(ProcessLookupError):
                            proc.terminate()
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=3.0)
                        except TimeoutError:
                            with contextlib.suppress(ProcessLookupError):
                                proc.kill()
                            with contextlib.suppress(Exception):
                                await proc.wait()
                stderr_fp.close()

        patch = extract_git_patch(repo_dir)
        if post_run_hook is not None:
            post_run_hook(repo_dir, record)

    added, removed = count_patch_lines(patch)
    patch_files = extract_patch_files(patch)
    llm_wait = _merged_interval_seconds(llm_intervals)
    tool_exec = _merged_interval_seconds(tool_intervals)
    busy = _merged_interval_seconds(llm_intervals + tool_intervals)

    record.wall_time_seconds = round(time.monotonic() - started_at, 3) if started_at else 0.0
    record.llm_wait_seconds = round(llm_wait, 3)
    record.tool_exec_seconds = round(tool_exec, 3)
    record.framework_overhead_seconds = (
        round(max(0.0, ask_elapsed - busy), 3) if ask_elapsed > 0.0 else 0.0
    )
    record.model_calls = model_calls
    record.compaction_count = compaction_count
    record.input_tokens = in_tokens if usage_seen > 0 else None
    record.output_tokens = out_tokens if usage_seen > 0 else None
    record.total_tokens = tot_tokens if usage_seen > 0 else None
    record.usage_complete = usage_seen > 0 and usage_seen == model_calls
    record.per_tool_stats = per_tool
    record.tool_error_codes = dict(sorted(tool_error_codes.items()))
    record.tool_calls_total = sum(v["calls"] for v in per_tool.values())
    record.tool_errors_total = sum(v["errors"] for v in per_tool.values())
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


def run_pi_task(task: EvalTask, **kwargs: Any) -> TaskRunArtifacts:
    """同步包装入口，与 ``benchmarks.runner.run_task`` 接口对称。"""

    return asyncio.run(run_pi_task_async(task, **kwargs))


__all__ = [
    "detect_pi_version",
    "run_pi_task",
    "run_pi_task_async",
]
