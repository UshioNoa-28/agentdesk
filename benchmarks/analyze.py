"""评估轨迹诊断、自动失败归因与多轮消融实验对比工具。

给定一个评估运行目录（含 ``results.jsonl`` 与逐题 ``trace.jsonl``），自动产出：
1. 核心总览指标（通过率、执行态分布、耗时、模型调用数、Token 消耗、压缩/子代理统计）；
2. 工具健康表（每个工具调用次数、失败次数与报错率，直接定位工具短板）；
3. 确定性失败归因分类（``empty_patch`` / ``no_verification`` / ``edit_friction`` /
   ``sandbox_blocked`` / ``budget_exceeded`` / ``wrong_fix`` / ``agent_error``）；
4. 双轮对照消融（仅在同一批共享题目上算净增益、新增修复题与回归退化题）。
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.schema import EvalRecord


@dataclass(slots=True)
class RunSummary:
    """单次批量评估运行的聚合指标。"""

    run_dir: Path
    run_id: str
    dataset: str
    model_id: str
    agent_revision: str
    total_tasks: int
    graded_tasks: int
    passed_tasks: int
    pass_rate: float
    non_empty_patch_rate: float = 0.0
    avg_patch_lines_changed: float = 0.0
    execution_counts: dict[str, int] = field(default_factory=dict)
    grading_counts: dict[str, int] = field(default_factory=dict)
    failure_categories: dict[str, int] = field(default_factory=dict)
    tool_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    tool_error_codes: dict[str, int] = field(default_factory=dict)
    avg_wall_time: float = 0.0
    median_wall_time: float = 0.0
    avg_startup_seconds: float = 0.0
    avg_llm_wait_seconds: float = 0.0
    avg_tool_exec_seconds: float = 0.0
    avg_framework_overhead_seconds: float = 0.0
    avg_model_calls: float = 0.0
    avg_tool_calls: float = 0.0
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    total_tokens: int | None = None
    avg_tokens_per_task: float | None = None
    tokens_per_solved: float | None = None
    avg_file_localization_recall: float | None = None
    avg_file_localization_precision: float | None = None
    file_localization_exact_rate: float | None = None
    records: list[EvalRecord] = field(default_factory=list)


@dataclass(slots=True)
class RunComparison:
    """两次运行在共享题集上的消融对照结果。"""

    baseline: RunSummary
    candidate: RunSummary
    shared_task_ids: list[str]
    baseline_passed: int
    candidate_passed: int
    newly_fixed: list[str]
    regressed: list[str]


def load_run_records(run_dir: Path) -> list[EvalRecord]:
    """优先读取 ``results.jsonl``，缺失时退回扫描逐题 ``*/result.json``。"""

    jsonl = run_dir / "results.jsonl"
    records: list[EvalRecord] = []
    if jsonl.is_file():
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(EvalRecord.from_dict(json.loads(line)))
        return records

    for child in sorted(run_dir.iterdir()):
        res_file = child / "result.json"
        if child.is_dir() and res_file.is_file():
            records.append(EvalRecord.from_dict(json.loads(res_file.read_text(encoding="utf-8"))))
    return records


def _inspect_trace_verification(trace_path: Path) -> tuple[bool, bool]:
    """检查轨迹中是否修改过代码、以及最后一次修改后是否运行过 ``bash`` 验证。"""

    if not trace_path.is_file():
        return False, False
    edited = False
    verified_after_edit = False
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("event") != "tool_call":
            continue
        name = str(ev.get("name") or "")
        if name in ("edit_file", "edit", "write_file", "write"):
            edited = True
            verified_after_edit = False
        elif name in ("bash", "run_background") and edited:
            verified_after_edit = True
    return edited, verified_after_edit


def classify_failure(record: EvalRecord, run_dir: Path) -> str | None:
    """根据执行状态、判分结果与工具轨迹给出确定性失败归因标签。"""

    if record.success:
        return None
    if record.execution_status == "infrastructure_error":
        return "infrastructure_error"
    if record.execution_status == "budget_exceeded":
        return "budget_exceeded"
    if record.execution_status == "agent_error":
        return "agent_error"
    if record.grading_status == "grader_error":
        return "grader_error"
    if record.grading_status == "not_run":
        return "not_graded"
    if not record.patch_non_empty:
        return "empty_patch"

    edit_calls = sum(
        int(record.per_tool_stats.get(t, {}).get("calls", 0)) for t in ("edit_file", "edit")
    )
    edit_errors = sum(
        int(record.per_tool_stats.get(t, {}).get("errors", 0)) for t in ("edit_file", "edit")
    )
    if edit_errors >= 3 or (edit_calls >= 2 and edit_errors / edit_calls > 0.5):
        return "edit_friction"

    trace_path = run_dir / record.task_id.replace("/", "__") / "trace.jsonl"
    edited, verified_after_edit = _inspect_trace_verification(trace_path)
    if edited and not verified_after_edit:
        return "no_verification"

    if record.permission_requests > 0:
        return "sandbox_blocked"

    return "wrong_fix"


def summarize_run(run_dir: Path) -> RunSummary:
    """汇总单次评估运行的全部指标与失败归因。"""

    records = load_run_records(run_dir)
    if not records:
        raise FileNotFoundError(f"No evaluation records found in {run_dir}")

    exec_counter: Counter[str] = Counter()
    grade_counter: Counter[str] = Counter()
    fail_counter: Counter[str] = Counter()
    err_code_counter: Counter[str] = Counter()
    tools: dict[str, dict[str, int]] = {}

    wall_times: list[float] = []
    startup_times: list[float] = []
    llm_wait_times: list[float] = []
    tool_exec_times: list[float] = []
    overhead_times: list[float] = []
    model_calls: list[int] = []
    tool_calls: list[int] = []
    patch_sizes: list[int] = []
    loc_recalls: list[float] = []
    loc_precisions: list[float] = []
    loc_exacts: list[bool] = []
    in_tokens = 0
    out_tokens = 0
    sum_tokens = 0
    has_tokens = False

    for rec in records:
        exec_counter[rec.execution_status] += 1
        grade_counter[rec.grading_status] += 1
        cat = classify_failure(rec, run_dir)
        rec.failure_category = cat
        if cat is not None:
            fail_counter[cat] += 1

        wall_times.append(rec.wall_time_seconds)
        startup_times.append(rec.startup_seconds)
        llm_wait_times.append(rec.llm_wait_seconds)
        tool_exec_times.append(rec.tool_exec_seconds)
        overhead_times.append(rec.framework_overhead_seconds)
        model_calls.append(rec.model_calls)
        tool_calls.append(rec.tool_calls_total)
        if rec.patch_non_empty:
            patch_sizes.append(rec.patch_lines_added + rec.patch_lines_removed)
        if rec.file_localization_recall is not None:
            loc_recalls.append(rec.file_localization_recall)
        if rec.file_localization_precision is not None:
            loc_precisions.append(rec.file_localization_precision)
        if rec.file_localization_exact is not None:
            loc_exacts.append(rec.file_localization_exact)

        if rec.input_tokens is not None:
            has_tokens = True
            in_tokens += rec.input_tokens
        if rec.output_tokens is not None:
            has_tokens = True
            out_tokens += rec.output_tokens
        if rec.total_tokens is not None:
            has_tokens = True
            sum_tokens += rec.total_tokens
        elif rec.input_tokens is not None or rec.output_tokens is not None:
            sum_tokens += (rec.input_tokens or 0) + (rec.output_tokens or 0)

        for tname, stat in rec.per_tool_stats.items():
            bucket = tools.setdefault(tname, {"calls": 0, "errors": 0})
            bucket["calls"] += int(stat.get("calls", 0))
            bucket["errors"] += int(stat.get("errors", 0))
        for code_key, cnt in rec.tool_error_codes.items():
            err_code_counter[code_key] += int(cnt)

    graded = sum(1 for r in records if r.grading_status in ("passed", "failed"))
    passed = sum(1 for r in records if r.success)
    non_empty = sum(1 for r in records if r.patch_non_empty)
    denom = graded if graded > 0 else len(records)

    total_tok_val = sum_tokens if has_tokens else None
    avg_tok_val = round(sum_tokens / len(records), 1) if has_tokens else None
    tok_per_solved = round(sum_tokens / passed, 1) if (has_tokens and passed > 0) else None

    first = records[0]
    return RunSummary(
        run_dir=run_dir,
        run_id=first.run_id or run_dir.name,
        dataset=first.dataset or "unknown",
        model_id=first.model_id or "unknown",
        agent_revision=first.agent_revision or "unknown",
        total_tasks=len(records),
        graded_tasks=graded,
        passed_tasks=passed,
        pass_rate=(passed / denom) if denom else 0.0,
        non_empty_patch_rate=(non_empty / len(records)) if records else 0.0,
        avg_patch_lines_changed=round(statistics.mean(patch_sizes), 1) if patch_sizes else 0.0,
        execution_counts=dict(exec_counter),
        grading_counts=dict(grade_counter),
        failure_categories=dict(fail_counter.most_common()),
        tool_stats=tools,
        tool_error_codes=dict(err_code_counter.most_common()),
        avg_wall_time=round(statistics.mean(wall_times), 2),
        median_wall_time=round(statistics.median(wall_times), 2),
        avg_startup_seconds=round(statistics.mean(startup_times), 2),
        avg_llm_wait_seconds=round(statistics.mean(llm_wait_times), 2),
        avg_tool_exec_seconds=round(statistics.mean(tool_exec_times), 2),
        avg_framework_overhead_seconds=round(statistics.mean(overhead_times), 2),
        avg_model_calls=round(statistics.mean(model_calls), 2),
        avg_tool_calls=round(statistics.mean(tool_calls), 2),
        total_input_tokens=in_tokens if has_tokens else None,
        total_output_tokens=out_tokens if has_tokens else None,
        total_tokens=total_tok_val,
        avg_tokens_per_task=avg_tok_val,
        tokens_per_solved=tok_per_solved,
        avg_file_localization_recall=(
            round(statistics.mean(loc_recalls), 4) if loc_recalls else None
        ),
        avg_file_localization_precision=(
            round(statistics.mean(loc_precisions), 4) if loc_precisions else None
        ),
        file_localization_exact_rate=(
            round(sum(1 for x in loc_exacts if x) / len(loc_exacts), 4) if loc_exacts else None
        ),
        records=records,
    )


def compare_runs(baseline_dir: Path, candidate_dir: Path) -> RunComparison:
    """在共享题集上精确对比 Baseline 与改进版本，避免题集不一致造成的假提升。"""

    base = summarize_run(baseline_dir)
    cand = summarize_run(candidate_dir)
    base_by_id = {r.task_id: r for r in base.records}
    cand_by_id = {r.task_id: r for r in cand.records}
    shared = sorted(set(base_by_id) & set(cand_by_id))

    newly_fixed = [
        tid for tid in shared if not base_by_id[tid].success and cand_by_id[tid].success
    ]
    regressed = [
        tid for tid in shared if base_by_id[tid].success and not cand_by_id[tid].success
    ]
    base_passed = sum(1 for tid in shared if base_by_id[tid].success)
    cand_passed = sum(1 for tid in shared if cand_by_id[tid].success)

    return RunComparison(
        baseline=base,
        candidate=cand,
        shared_task_ids=shared,
        baseline_passed=base_passed,
        candidate_passed=cand_passed,
        newly_fixed=newly_fixed,
        regressed=regressed,
    )


def render_summary_markdown(summary: RunSummary) -> str:
    """把单次运行汇总渲染成可读的 Markdown 实验诊断报告。"""

    lines: list[str] = [
        f"# Eval Report: `{summary.run_id}`",
        "",
        f"- **Dataset**: `{summary.dataset}` ({summary.total_tasks} tasks, "
        f"{summary.graded_tasks} graded)",
        f"- **Model**: `{summary.model_id}` | **Agent Rev**: `{summary.agent_revision}`",
        f"- **Pass Rate**: **{summary.passed_tasks}/{summary.graded_tasks or summary.total_tasks} "
        f"({summary.pass_rate * 100:.1f}%)** | "
        f"**Non-Empty Patch**: `{summary.non_empty_patch_rate * 100:.1f}%` "
        f"(avg `{summary.avg_patch_lines_changed:.1f}` lines changed)",
        (
            f"- **Latency Breakdown (avg)**: total `{summary.avg_wall_time:.2f}s` "
            f"(median `{summary.median_wall_time:.2f}s`) = "
            f"startup `{summary.avg_startup_seconds:.2f}s` | "
            f"llm_wait `{summary.avg_llm_wait_seconds:.2f}s` | "
            f"tool_exec `{summary.avg_tool_exec_seconds:.2f}s` | "
            f"framework_overhead `{summary.avg_framework_overhead_seconds:.2f}s`"
        ),
        f"- **Activity**: avg `{summary.avg_model_calls:.1f}` model calls, "
        f"`{summary.avg_tool_calls:.1f}` tool calls",
    ]
    if summary.total_input_tokens is not None and summary.total_output_tokens is not None:
        tok_parts = [
            f"`{summary.total_input_tokens:,}` in / `{summary.total_output_tokens:,}` out",
        ]
        if summary.avg_tokens_per_task is not None:
            tok_parts.append(f"avg `{summary.avg_tokens_per_task:,.0f}`/task")
        if summary.tokens_per_solved is not None:
            tok_parts.append(f"`{summary.tokens_per_solved:,.0f}`/solved")
        lines.append("- **Tokens**: " + " | ".join(tok_parts))

    if (
        summary.avg_file_localization_recall is not None
        and summary.avg_file_localization_precision is not None
        and summary.file_localization_exact_rate is not None
    ):
        lines.append(
            f"- **File Localization (vs golden)**: "
            f"recall `{summary.avg_file_localization_recall * 100:.1f}%` | "
            f"precision `{summary.avg_file_localization_precision * 100:.1f}%` | "
            f"exact `{summary.file_localization_exact_rate * 100:.1f}%`"
        )

    if summary.failure_categories:
        lines.extend(["", "## Failure Taxonomy", "", "| Category | Count |", "| --- | ---: |"])
        for cat, cnt in summary.failure_categories.items():
            lines.append(f"| `{cat}` | {cnt} |")

    if summary.tool_stats:
        lines.extend(
            [
                "",
                "## Tool Health",
                "",
                "| Tool | Calls | Errors | Error Rate |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for name, stat in sorted(
            summary.tool_stats.items(), key=lambda kv: (-kv[1]["calls"], kv[0])
        ):
            calls = stat["calls"]
            errs = stat["errors"]
            rate = (errs / calls * 100.0) if calls else 0.0
            lines.append(f"| `{name}` | {calls} | {errs} | {rate:.1f}% |")

    if summary.tool_error_codes:
        lines.extend(
            [
                "",
                "## Tool Error Codes",
                "",
                "| Tool:Code | Count |",
                "| --- | ---: |",
            ]
        )
        for code_key, cnt in list(summary.tool_error_codes.items())[:15]:
            lines.append(f"| `{code_key}` | {cnt} |")

    failed = [r for r in summary.records if not r.success]
    if failed:
        lines.extend(
            [
                "",
                "## Per-Task Breakdown (Non-Passing)",
                "",
                (
                    "| Task | Exec | Grade | Category | Patch | File Loc (R/P) | "
                    "Calls | Tools | Wall / LLM / Tool / Ovh |"
                ),
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in failed:
            patch_str = f"+{r.patch_lines_added}/-{r.patch_lines_removed}"
            if (
                r.file_localization_recall is not None
                and r.file_localization_precision is not None
            ):
                loc_str = (
                    f"{r.file_localization_recall * 100:.0f}%/"
                    f"{r.file_localization_precision * 100:.0f}%"
                )
            else:
                loc_str = "-"
            time_str = (
                f"{r.wall_time_seconds:.1f}s / {r.llm_wait_seconds:.1f}s / "
                f"{r.tool_exec_seconds:.1f}s / {r.framework_overhead_seconds:.1f}s"
            )
            lines.append(
                f"| `{r.task_id}` | `{r.execution_status}` | `{r.grading_status}` | "
                f"`{r.failure_category or '-'}` | `{patch_str}` | `{loc_str}` | "
                f"{r.model_calls} | {r.tool_calls_total} | `{time_str}` |"
            )

    return "\n".join(lines) + "\n"


def render_comparison_markdown(comp: RunComparison) -> str:
    """渲染双轮消融实验对比 Markdown。"""

    n = len(comp.shared_task_ids)
    base_rate = (comp.baseline_passed / n * 100.0) if n else 0.0
    cand_rate = (comp.candidate_passed / n * 100.0) if n else 0.0
    delta = cand_rate - base_rate

    def _fmt_tok(val: int | float | None) -> str:
        if val is None:
            return "n/a"
        return f"{val:,.0f}"

    def _fmt_pct(val: float | None) -> str:
        return f"{val * 100:.1f}%" if val is not None else "n/a"

    base = comp.baseline
    cand = comp.candidate
    ne_delta = (cand.non_empty_patch_rate - base.non_empty_patch_rate) * 100.0
    ovh_delta = cand.avg_framework_overhead_seconds - base.avg_framework_overhead_seconds

    lines: list[str] = [
        f"# Ablation Comparison: `{base.run_id}` vs `{cand.run_id}`",
        "",
        f"Shared tasks: **{n}**",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Pass Rate (shared) | {comp.baseline_passed}/{n} ({base_rate:.1f}%) | "
            f"{comp.candidate_passed}/{n} ({cand_rate:.1f}%) | {delta:+.1f} pp |"
        ),
        (
            f"| Non-Empty Patch Rate | {base.non_empty_patch_rate * 100:.1f}% | "
            f"{cand.non_empty_patch_rate * 100:.1f}% | {ne_delta:+.1f} pp |"
        ),
        (
            f"| Avg Startup Time | {base.avg_startup_seconds:.2f}s | "
            f"{cand.avg_startup_seconds:.2f}s | "
            f"{cand.avg_startup_seconds - base.avg_startup_seconds:+.2f}s |"
        ),
        (
            f"| Avg Tool Exec Time | {base.avg_tool_exec_seconds:.2f}s | "
            f"{cand.avg_tool_exec_seconds:.2f}s | "
            f"{cand.avg_tool_exec_seconds - base.avg_tool_exec_seconds:+.2f}s |"
        ),
        (
            f"| Avg Framework Overhead | {base.avg_framework_overhead_seconds:.2f}s | "
            f"{cand.avg_framework_overhead_seconds:.2f}s | {ovh_delta:+.2f}s |"
        ),
        (
            f"| Avg LLM Wait Time | {comp.baseline.avg_llm_wait_seconds:.2f}s | "
            f"{comp.candidate.avg_llm_wait_seconds:.2f}s | "
            f"{comp.candidate.avg_llm_wait_seconds - comp.baseline.avg_llm_wait_seconds:+.2f}s |"
        ),
        (
            f"| Avg Wall Time | {comp.baseline.avg_wall_time:.1f}s | "
            f"{comp.candidate.avg_wall_time:.1f}s | "
            f"{comp.candidate.avg_wall_time - comp.baseline.avg_wall_time:+.1f}s |"
        ),
        (
            f"| Avg Model Calls | {comp.baseline.avg_model_calls:.1f} | "
            f"{comp.candidate.avg_model_calls:.1f} | "
            f"{comp.candidate.avg_model_calls - comp.baseline.avg_model_calls:+.1f} |"
        ),
        (
            f"| Avg Tokens / Task | {_fmt_tok(comp.baseline.avg_tokens_per_task)} | "
            f"{_fmt_tok(comp.candidate.avg_tokens_per_task)} | - |"
        ),
        (
            f"| Tokens / Solved | {_fmt_tok(comp.baseline.tokens_per_solved)} | "
            f"{_fmt_tok(comp.candidate.tokens_per_solved)} | - |"
        ),
        (
            f"| File Loc Recall | {_fmt_pct(comp.baseline.avg_file_localization_recall)} | "
            f"{_fmt_pct(comp.candidate.avg_file_localization_recall)} | - |"
        ),
        (
            f"| File Loc Exact | {_fmt_pct(comp.baseline.file_localization_exact_rate)} | "
            f"{_fmt_pct(comp.candidate.file_localization_exact_rate)} | - |"
        ),
        "",
        f"- **Newly Fixed ({len(comp.newly_fixed)})**: "
        + (", ".join(f"`{t}`" for t in comp.newly_fixed) or "(none)"),
        f"- **Regressions ({len(comp.regressed)})**: "
        + (", ".join(f"`{t}`" for t in comp.regressed) or "(none)"),
    ]
    return "\n".join(lines) + "\n"


def export_summary_json(summary: RunSummary) -> dict[str, Any]:
    return {
        "run_id": summary.run_id,
        "dataset": summary.dataset,
        "model_id": summary.model_id,
        "agent_revision": summary.agent_revision,
        "total_tasks": summary.total_tasks,
        "graded_tasks": summary.graded_tasks,
        "passed_tasks": summary.passed_tasks,
        "pass_rate": round(summary.pass_rate, 4),
        "non_empty_patch_rate": round(summary.non_empty_patch_rate, 4),
        "avg_patch_lines_changed": summary.avg_patch_lines_changed,
        "execution_counts": summary.execution_counts,
        "grading_counts": summary.grading_counts,
        "failure_categories": summary.failure_categories,
        "tool_stats": summary.tool_stats,
        "tool_error_codes": summary.tool_error_codes,
        "avg_wall_time": summary.avg_wall_time,
        "median_wall_time": summary.median_wall_time,
        "avg_startup_seconds": summary.avg_startup_seconds,
        "avg_llm_wait_seconds": summary.avg_llm_wait_seconds,
        "avg_tool_exec_seconds": summary.avg_tool_exec_seconds,
        "avg_framework_overhead_seconds": summary.avg_framework_overhead_seconds,
        "avg_model_calls": summary.avg_model_calls,
        "avg_tool_calls": summary.avg_tool_calls,
        "total_input_tokens": summary.total_input_tokens,
        "total_output_tokens": summary.total_output_tokens,
        "total_tokens": summary.total_tokens,
        "avg_tokens_per_task": summary.avg_tokens_per_task,
        "tokens_per_solved": summary.tokens_per_solved,
        "avg_file_localization_recall": summary.avg_file_localization_recall,
        "avg_file_localization_precision": summary.avg_file_localization_precision,
        "file_localization_exact_rate": summary.file_localization_exact_rate,
    }


__all__ = [
    "RunComparison",
    "RunSummary",
    "classify_failure",
    "compare_runs",
    "export_summary_json",
    "load_run_records",
    "render_comparison_markdown",
    "render_summary_markdown",
    "summarize_run",
]
