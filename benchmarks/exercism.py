"""零 Docker 本地 Python Coding Agent 基准适配器（Exercism Python / Aider 风格）。

从官方 ``exercism/python`` 仓库拉取练习题到本地 ``data/benchmarks/exercism-python``，
每题提供清晰需求文档与独立官方 ``pytest`` 验收套件，直接在 ``bwrap`` 沙箱内运行，
适合作为快速、低成本的开发调试集（Dev Set）。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from benchmarks.runner import REPO_ROOT, TaskRunArtifacts, run_task
from benchmarks.schema import EvalBudget, EvalRecord, EvalTask, GradeResult

DEFAULT_EXERCISM_REPO_URL = "https://github.com/exercism/python.git"
DEFAULT_EXERCISM_CACHE_DIR = REPO_ROOT / "data" / "benchmarks" / "exercism-python"

# 固定 20 道中等到较难的 Python 实践题（涵盖解析器、状态机、图/算法、矩阵、OOP、边界处理），
# 事先锁定题单，避免按结果挑题。
DEFAULT_EXERCISM_SLUGS: tuple[str, ...] = (
    "affine-cipher",
    "bank-account",
    "book-store",
    "bowling",
    "change",
    "connect",
    "custom-set",
    "dominoes",
    "dot-dsl",
    "forth",
    "grep",
    "knapsack",
    "ledger",
    "markdown",
    "minesweeper",
    "ocr-numbers",
    "pov",
    "rational-numbers",
    "react",
    "rest-api",
)

_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed")
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error)")


def pull_exercism_dataset(
    *,
    cache_dir: Path = DEFAULT_EXERCISM_CACHE_DIR,
    repo_url: str = DEFAULT_EXERCISM_REPO_URL,
) -> Path:
    """浅克隆或更新官方 ``exercism/python`` 到本地缓存目录（不进 git）。"""

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if (cache_dir / ".git").exists():
        subprocess.run(
            ["git", "pull", "--ff-only", "-q"],
            cwd=cache_dir,
            check=True,
        )
        return cache_dir
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(cache_dir)],
        check=True,
    )
    return cache_dir


def list_exercism_slugs(cache_dir: Path = DEFAULT_EXERCISM_CACHE_DIR) -> list[str]:
    """列出本地缓存中全部可用的 practice 题目 slug。"""

    practice_dir = cache_dir / "exercises" / "practice"
    if not practice_dir.is_dir():
        return []
    slugs: list[str] = []
    for child in sorted(practice_dir.iterdir()):
        if not child.is_dir():
            continue
        if any(child.glob("*_test.py")) and (child / ".docs" / "instructions.md").is_file():
            slugs.append(child.name)
    return slugs


def _read_exercise_instructions(exercise_dir: Path) -> str:
    docs_dir = exercise_dir / ".docs"
    parts: list[str] = []
    for name in ("introduction.md", "instructions.md", "instructions.append.md"):
        doc = docs_dir / name
        if doc.is_file():
            content = doc.read_text(encoding="utf-8").strip()
            if content:
                parts.append(content)
    return "\n\n".join(parts)


def load_exercism_tasks(
    *,
    cache_dir: Path = DEFAULT_EXERCISM_CACHE_DIR,
    slugs: Sequence[str] | None = None,
    limit: int | None = None,
    show_tests: bool = False,
) -> list[EvalTask]:
    """加载 Exercism Python 题目为通用 ``EvalTask`` 列表。"""

    practice_dir = cache_dir / "exercises" / "practice"
    if not practice_dir.is_dir():
        raise FileNotFoundError(
            f"Exercism cache not found at {cache_dir}. "
            "Run `uv run python -m benchmarks pull-exercism` first."
        )

    available = set(list_exercism_slugs(cache_dir))
    if slugs:
        chosen = [s.strip() for s in slugs if s.strip()]
    else:
        chosen = [s for s in DEFAULT_EXERCISM_SLUGS if s in available]
        if not chosen:
            chosen = sorted(available)

    if limit is not None and limit > 0:
        chosen = chosen[:limit]

    tasks: list[EvalTask] = []
    for slug in chosen:
        ex_dir = practice_dir / slug
        if slug not in available:
            raise FileNotFoundError(f"Exercism task not found in cache: {slug}")
        instructions = _read_exercise_instructions(ex_dir)
        stub_files = sorted(
            p.name
            for p in ex_dir.glob("*.py")
            if not p.name.endswith("_test.py") and p.name != "__init__.py"
        )
        test_hint = (
            "The unit test file is present in the repository; run pytest to verify your solution."
            if show_tests
            else (
                "Official acceptance tests are hidden during execution. "
                "Write your own thorough edge-case checks with python/pytest before finishing."
            )
        )
        prompt = (
            f"# Exercise: {slug}\n\n"
            f"Target file(s) to implement: {', '.join(stub_files) or '(inspect repo)'}\n"
            f"{test_hint}\n\n"
            f"{instructions}\n"
        )
        tasks.append(
            EvalTask(
                task_id=f"exercism/{slug}",
                dataset="exercism-python",
                prompt=prompt,
                repo_source=ex_dir,
                metadata={
                    "slug": slug,
                    "exercise_dir": str(ex_dir),
                    "stub_files": stub_files,
                    "show_tests": show_tests,
                },
            )
        )
    return tasks


def stage_exercism_repo(task: EvalTask, dest_dir: Path) -> None:
    """为单道 Exercism 题构建干净工作副本：严禁带入 ``.meta/example.py`` 参考答案。"""

    ex_dir = Path(str(task.metadata["exercise_dir"]))
    show_tests = bool(task.metadata.get("show_tests", False))
    dest_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(ex_dir.iterdir()):
        if src.name in (".meta", "__pycache__", ".pytest_cache"):
            continue
        if src.is_dir():
            if src.name == ".docs":
                shutil.copytree(src, dest_dir / ".docs")
            continue
        if src.suffix == ".py":
            if src.name.endswith("_test.py") and not show_tests:
                continue
            shutil.copy2(src, dest_dir / src.name)


def grade_exercism_workspace(
    candidate_dir: Path,
    exercise_dir: Path,
    *,
    timeout_seconds: int = 60,
) -> GradeResult:
    """在独立临时目录中合并候选代码与官方测试套件并跑 ``pytest`` 判分。"""

    result = GradeResult()
    test_files = sorted(exercise_dir.glob("*_test.py"))
    if not test_files:
        result.grading_status = "grader_error"
        result.notes.append(f"No *_test.py found in {exercise_dir}")
        return result

    with tempfile.TemporaryDirectory(prefix="exercism-grade-") as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir(parents=True)
        for src in candidate_dir.glob("*.py"):
            if not src.name.endswith("_test.py"):
                shutil.copy2(src, stage / src.name)
        for tf in test_files:
            shutil.copy2(tf, stage / tf.name)

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short"],
                cwd=stage,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            result.grading_status = "failed"
            result.notes.append(f"Grader pytest timed out after {timeout_seconds}s")
            return result
        except Exception as exc:  # noqa: BLE001
            result.grading_status = "grader_error"
            result.notes.append(f"Grader failed to invoke pytest: {exc}")
            return result

        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        passed_m = _PYTEST_PASSED_RE.search(combined)
        failed_m = _PYTEST_FAILED_RE.search(combined)
        result.passed_tests = int(passed_m.group(1)) if passed_m else 0
        result.failed_tests = int(failed_m.group(1)) if failed_m else 0
        result.details = {
            "returncode": proc.returncode,
            "output_tail": combined.strip()[-2000:],
        }
        if proc.returncode == 0 and result.passed_tests > 0:
            result.grading_status = "passed"
        elif proc.returncode in (1, 2):
            result.grading_status = "failed"
        else:
            result.grading_status = "grader_error"
            result.notes.append(f"Unexpected pytest exit code: {proc.returncode}")
        return result


def run_exercism_benchmark(
    tasks: Sequence[EvalTask],
    *,
    run_id: str,
    run_dir: Path,
    budget: EvalBudget,
    model_id: str | None = None,
    model_section: dict[str, Any] | None = None,
    repeat_index: int = 0,
) -> list[TaskRunArtifacts]:
    """顺序执行 Exercism 题集，在每题隔离目录销毁前直接完成官方 ``pytest`` 判分。"""

    run_dir.mkdir(parents=True, exist_ok=True)
    results_jsonl = run_dir / "results.jsonl"
    artifacts_list: list[TaskRunArtifacts] = []

    for idx, task in enumerate(tasks, 1):
        ex_dir = Path(str(task.metadata["exercise_dir"]))
        grade_holder: list[GradeResult] = []

        def _grade_hook(
            repo_dir: Path,
            rec: EvalRecord,
            *,
            _ex: Path = ex_dir,
            _holder: list[GradeResult] = grade_holder,
        ) -> None:
            g = grade_exercism_workspace(repo_dir, _ex)
            _holder.append(g)
            rec.grading_status = g.grading_status
            rec.success = (
                rec.execution_status == "completed" and g.grading_status == "passed"
            )
            rec.grade_details = {
                "passed_tests": g.passed_tests,
                "failed_tests": g.failed_tests,
                "notes": g.notes,
                **g.details,
            }

        print(f"[{idx}/{len(tasks)}] Running {task.task_id} ...", flush=True)
        art = run_task(
            task,
            run_id=run_id,
            run_dir=run_dir,
            budget=budget,
            model_id=model_id,
            model_section=model_section,
            repeat_index=repeat_index,
            prepare_repo=stage_exercism_repo,
            post_run_hook=_grade_hook,
        )
        artifacts_list.append(art)
        with results_jsonl.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(art.record.to_dict(), ensure_ascii=False) + "\n")
        status_tag = "PASS" if art.record.success else art.record.grading_status.upper()
        print(
            f"    -> {status_tag} ({art.record.execution_status}) "
            f"| {art.record.wall_time_seconds:.1f}s "
            f"| calls={art.record.model_calls} tools={art.record.tool_calls_total}",
            flush=True,
        )

    return artifacts_list


__all__ = [
    "DEFAULT_EXERCISM_CACHE_DIR",
    "DEFAULT_EXERCISM_SLUGS",
    "grade_exercism_workspace",
    "list_exercism_slugs",
    "load_exercism_tasks",
    "pull_exercism_dataset",
    "run_exercism_benchmark",
    "stage_exercism_repo",
]
