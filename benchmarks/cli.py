"""AgentDesk 离线评估统一命令行入口：``uv run python -m benchmarks <subcommand>``。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.analyze import (
    compare_runs,
    render_comparison_markdown,
    render_summary_markdown,
    summarize_run,
)
from benchmarks.exercism import (
    DEFAULT_EXERCISM_CACHE_DIR,
    list_exercism_slugs,
    load_exercism_tasks,
    pull_exercism_dataset,
    run_exercism_benchmark,
)
from benchmarks.runner import REPO_ROOT
from benchmarks.schema import EvalBudget
from benchmarks.swebench import (
    DEFAULT_SWEBENCH_CACHE_FILE,
    DEFAULT_SWEBENCH_DATASET,
    load_swebench_rows,
    merge_swebench_report,
    pull_swebench_verified,
    run_swebench_benchmark,
    select_swebench_tasks,
)

DEFAULT_RUNS_ROOT = REPO_ROOT / "data" / "eval_runs"


def _default_run_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}"


def _split_csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="AgentDesk Coding Agent Evaluation Harness (Exercism & SWE-bench Verified).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- pull-exercism -------------------------------------------------
    p_pull_ex = sub.add_parser(
        "pull-exercism",
        help="Clone/update official exercism/python exercises into local cache.",
    )
    p_pull_ex.add_argument("--cache-dir", type=Path, default=DEFAULT_EXERCISM_CACHE_DIR)
    p_pull_ex.add_argument("--repo-url", default="https://github.com/exercism/python.git")

    # -- run-exercism --------------------------------------------------
    p_run_ex = sub.add_parser(
        "run-exercism",
        help="Run AgentDesk headless on Exercism Python tasks and grade with pytest.",
    )
    p_run_ex.add_argument("--cache-dir", type=Path, default=DEFAULT_EXERCISM_CACHE_DIR)
    p_run_ex.add_argument("--slugs", default=None, help="Comma-separated exercise slugs.")
    p_run_ex.add_argument("--limit", type=int, default=10, help="Number of tasks to run.")
    p_run_ex.add_argument(
        "--show-tests",
        action="store_true",
        help="Include official *_test.py in workspace (Aider-style iterative debug mode).",
    )
    _add_common_run_args(p_run_ex, default_prefix="exercism")

    # -- pull-swebench -------------------------------------------------
    p_pull_sw = sub.add_parser(
        "pull-swebench",
        help="Download SWE-bench Verified dataset metadata into local JSONL cache.",
    )
    p_pull_sw.add_argument(
        "--dataset",
        default=DEFAULT_SWEBENCH_DATASET,
        help=f"HuggingFace dataset name (default: {DEFAULT_SWEBENCH_DATASET}).",
    )
    p_pull_sw.add_argument("--output", type=Path, default=DEFAULT_SWEBENCH_CACHE_FILE)
    p_pull_sw.add_argument("--max-rows", type=int, default=500)
    p_pull_sw.add_argument(
        "--api-base",
        default=None,
        help="Optional HuggingFace datasets-server base URL (or HF_DATASETS_SERVER env).",
    )

    # -- run-swebench --------------------------------------------------
    p_run_sw = sub.add_parser(
        "run-swebench",
        help="Run AgentDesk headless on SWE-bench Verified tasks and emit predictions.jsonl.",
    )
    p_run_sw.add_argument("--cache-file", type=Path, default=DEFAULT_SWEBENCH_CACHE_FILE)
    p_run_sw.add_argument("--ids", default=None, help="Comma-separated SWE-bench instance_ids.")
    p_run_sw.add_argument("--repos", default=None, help="Comma-separated owner/repo filters.")
    p_run_sw.add_argument("--limit", type=int, default=10, help="Max tasks to run.")
    p_run_sw.add_argument(
        "--all-repos",
        action="store_true",
        help="Include all repos instead of defaulting to lightweight Python repos.",
    )
    p_run_sw.add_argument(
        "--no-docker-testbed",
        action="store_true",
        help="Disable official SWE-bench Docker testbed bridge and use host git mirror only.",
    )
    p_run_sw.add_argument(
        "--agent",
        choices=("agentdesk", "pi"),
        default="agentdesk",
        help="Agent runtime backend to evaluate (default: agentdesk).",
    )
    _add_common_run_args(p_run_sw, default_prefix="swebench")

    # -- merge-swebench ------------------------------------------------
    p_merge = sub.add_parser(
        "merge-swebench",
        help="Merge official swebench Docker evaluation JSON report back into a run dir.",
    )
    p_merge.add_argument("run_dir", type=Path)
    p_merge.add_argument("report_json", type=Path)

    # -- analyze -------------------------------------------------------
    p_ana = sub.add_parser(
        "analyze",
        help="Analyze one run dir (metrics + failure taxonomy) or compare two run dirs.",
    )
    p_ana.add_argument("run_dirs", nargs="+", type=Path, help="1 run dir, or 2 (base cand).")
    p_ana.add_argument("--out", type=Path, default=None, help="Optional Markdown output path.")

    return parser


def _add_common_run_args(p: argparse.ArgumentParser, *, default_prefix: str) -> None:
    p.add_argument("--run-id", default=None, help=f"Custom run id (default: {default_prefix}-ts).")
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument("--model", default=None, help="Model id from .agent-desk/settings.json.")
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--wall-time", type=float, default=600.0, help="Per-task wall time (seconds).")
    p.add_argument(
        "--sandbox-mode",
        choices=("default", "bypass"),
        default="default",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "pull-exercism":
        path = pull_exercism_dataset(cache_dir=args.cache_dir, repo_url=args.repo_url)
        slugs = list_exercism_slugs(path)
        print(f"Exercism cache ready at {path} ({len(slugs)} practice exercises available).")
        return 0

    if args.command == "run-exercism":
        tasks = load_exercism_tasks(
            cache_dir=args.cache_dir,
            slugs=_split_csv(args.slugs),
            limit=args.limit,
            show_tests=args.show_tests,
        )
        run_id = args.run_id or _default_run_id("exercism")
        run_dir = args.runs_root / run_id
        budget = EvalBudget(
            wall_time_seconds=args.wall_time,
            max_turns=args.max_turns,
            sandbox_mode=args.sandbox_mode,
        )
        run_exercism_benchmark(
            tasks,
            run_id=run_id,
            run_dir=run_dir,
            budget=budget,
            model_id=args.model,
        )
        summary = summarize_run(run_dir)
        report = render_summary_markdown(summary)
        (run_dir / "report.md").write_text(report, encoding="utf-8")
        print("\n" + report)
        return 0

    if args.command == "pull-swebench":
        path = pull_swebench_verified(
            output_file=args.output,
            dataset=args.dataset,
            max_rows=args.max_rows,
            api_base=args.api_base,
        )
        rows = load_swebench_rows(path)
        print(f"SWE-bench dataset ({args.dataset}) cached at {path} ({len(rows)} instances).")
        return 0

    if args.command == "run-swebench":
        tasks = select_swebench_tasks(
            cache_file=args.cache_file,
            instance_ids=_split_csv(args.ids),
            repos=_split_csv(args.repos),
            limit=args.limit,
            lightweight_only=not args.all_repos,
        )
        run_id = args.run_id or _default_run_id("swebench")
        run_dir = args.runs_root / run_id
        budget = EvalBudget(
            wall_time_seconds=args.wall_time,
            max_turns=args.max_turns,
            sandbox_mode=args.sandbox_mode,
        )
        _, pred_path = run_swebench_benchmark(
            tasks,
            run_id=run_id,
            run_dir=run_dir,
            budget=budget,
            model_id=args.model,
            use_docker_testbed=not args.no_docker_testbed,
            agent_backend=args.agent,
        )
        summary = summarize_run(run_dir)
        report = render_summary_markdown(summary)
        (run_dir / "report.md").write_text(report, encoding="utf-8")
        print("\n" + report)
        print(f"Predictions written to: {pred_path}")
        print(
            "Next step (official Docker grading):\n"
            "  uv run --with 'swebench<5' python -m swebench.harness.run_evaluation "
            "--dataset_name princeton-nlp/SWE-bench_Verified "
            f"--predictions_path {pred_path} --max_workers 2 --run_id {run_id}"
        )
        return 0

    if args.command == "merge-swebench":
        updated = merge_swebench_report(args.run_dir, args.report_json)
        summary = summarize_run(args.run_dir)
        report = render_summary_markdown(summary)
        (args.run_dir / "report.md").write_text(report, encoding="utf-8")
        print(f"Merged {len(updated)} tasks.\n\n{report}")
        return 0

    if args.command == "analyze":
        if len(args.run_dirs) == 1:
            report = render_summary_markdown(summarize_run(args.run_dirs[0]))
        elif len(args.run_dirs) == 2:
            report = render_comparison_markdown(compare_runs(args.run_dirs[0], args.run_dirs[1]))
        else:
            raise SystemExit("analyze accepts 1 run_dir or 2 run_dirs (baseline candidate).")
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report, encoding="utf-8")
        print(report)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
