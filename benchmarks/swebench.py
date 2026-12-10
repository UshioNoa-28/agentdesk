"""SWE-bench Verified 适配器：拉取公开题集、复用本地镜像克隆、导出官方 ``predictions.jsonl``。

完整评测链路：
1. ``pull_swebench_verified``：直接经 HuggingFace Datasets Server API（纯 ``httpx``，
   无需重型依赖）缓存 ``princeton-nlp/SWE-bench_Verified`` 到本地
   ``data/benchmarks/swebench_verified.jsonl``；
2. ``run_swebench_benchmark``：为每题从本地 bare git mirror 快速检出 ``base_commit``，
   运行正式 AgentDesk Headless Runner，写出轨迹与官方格式 ``predictions.jsonl``；
3. 官方 Docker 判分：把 ``predictions.jsonl`` 交给官方 ``swebench.harness.run_evaluation``
   跑容器测试后，可用 ``merge_swebench_report`` 把权威 ``resolved_ids`` 回填到本运行目录的
   ``results.jsonl`` 与 ``analyze`` 报告。
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import stat
import subprocess
import uuid
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from benchmarks.pi_runner import run_pi_task
from benchmarks.runner import REPO_ROOT, TaskRunArtifacts, extract_patch_files, run_task
from benchmarks.schema import EvalBudget, EvalRecord, EvalTask

DEFAULT_SWEBENCH_DATASET = "princeton-nlp/SWE-bench_Verified"
DEFAULT_SWEBENCH_CACHE_FILE = REPO_ROOT / "data" / "benchmarks" / "swebench_verified.jsonl"
DEFAULT_REPO_MIRROR_DIR = REPO_ROOT / "data" / "benchmarks" / "repos"
DEFAULT_SWEBENCH_IMAGE_PREFIX = "docker.io/swebench/sweb.eval.x86_64."
_TESTBED_BIN_DIR = "/opt/miniconda3/envs/testbed/bin"
_TESTBED_SHIM_TOOLS: tuple[str, ...] = (
    "python",
    "python3",
    "pytest",
    "pip",
    "tox",
    "sphinx-build",
    "django-admin",
)

# 轻量纯 Python 仓库（单机拉镜像和跑测试最快，适合作为固定 20~30 题子集默认过滤）
LIGHTWEIGHT_PYTHON_REPOS: tuple[str, ...] = (
    "psf/requests",
    "pallets/flask",
    "pytest-dev/pytest",
    "mwaskom/seaborn",
    "pydata/xarray",
    "django/django",
)


def pull_swebench_verified(
    *,
    output_file: Path = DEFAULT_SWEBENCH_CACHE_FILE,
    dataset: str = DEFAULT_SWEBENCH_DATASET,
    split: str = "test",
    max_rows: int = 500,
    page_size: int = 100,
    api_base: str | None = None,
) -> Path:
    """从 HuggingFace Datasets Server 分页拉取 SWE-bench Verified 元数据到本地 JSONL。"""

    base = (
        api_base
        or os.environ.get("HF_DATASETS_SERVER")
        or "https://datasets-server.huggingface.co"
    ).rstrip("/")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        offset = 0
        while offset < max_rows:
            length = min(page_size, max_rows - offset)
            resp = client.get(
                f"{base}/rows",
                params={
                    "dataset": dataset,
                    "config": "default",
                    "split": split,
                    "offset": offset,
                    "length": length,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("rows") or []
            if not batch:
                break
            for item in batch:
                row = item.get("row")
                if isinstance(row, dict) and row.get("instance_id"):
                    rows.append(row)
            if len(batch) < length:
                break
            offset += len(batch)

    if not rows:
        raise RuntimeError(f"Fetched 0 rows from {base}/rows for dataset={dataset}")

    with output_file.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_file


def load_swebench_rows(cache_file: Path = DEFAULT_SWEBENCH_CACHE_FILE) -> list[dict[str, Any]]:
    """读取本地缓存的 SWE-bench JSONL 行。"""

    if not cache_file.is_file():
        raise FileNotFoundError(
            f"SWE-bench cache not found at {cache_file}. "
            "Run `uv run python -m benchmarks pull-swebench` first."
        )
    rows: list[dict[str, Any]] = []
    with cache_file.open("r", encoding="utf-8") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            if isinstance(data, dict) and data.get("instance_id"):
                rows.append(data)
    return rows


def select_swebench_tasks(
    *,
    cache_file: Path = DEFAULT_SWEBENCH_CACHE_FILE,
    instance_ids: Sequence[str] | None = None,
    repos: Sequence[str] | None = None,
    limit: int | None = 20,
    lightweight_only: bool = True,
    include_hints: bool = False,
) -> list[EvalTask]:
    """按确定性规则（按 instance_id 排序）筛选 SWE-bench 题目。

    说明：
    - 默认 ``include_hints=False``，严格遵守官方 SWE-bench 无提示评测协议；
    - ``row["patch"]`` 仅解析为 ``metadata["golden_files"]`` 用于跑完后的文件定位指标，
      绝不进入模型 prompt。
    """

    rows = load_swebench_rows(cache_file)
    by_id = {str(r["instance_id"]): r for r in rows}

    if instance_ids:
        selected_rows: list[dict[str, Any]] = []
        for iid in instance_ids:
            clean = iid.strip()
            if not clean:
                continue
            if clean not in by_id:
                raise KeyError(f"SWE-bench instance_id not found: {clean}")
            selected_rows.append(by_id[clean])
    else:
        repo_filter = (
            set(r.strip() for r in repos if r.strip())
            if repos
            else (set(LIGHTWEIGHT_PYTHON_REPOS) if lightweight_only else None)
        )
        selected_rows = [
            r for r in rows if repo_filter is None or str(r.get("repo") or "") in repo_filter
        ]
        selected_rows.sort(key=lambda r: str(r["instance_id"]))
        if limit is not None and limit > 0:
            selected_rows = selected_rows[:limit]

    tasks: list[EvalTask] = []
    for row in selected_rows:
        iid = str(row["instance_id"])
        repo = str(row["repo"])
        base_commit = str(row["base_commit"])
        problem = str(row.get("problem_statement") or "").strip()
        hints = str(row.get("hints_text") or "").strip() if include_hints else ""
        golden_files = extract_patch_files(str(row.get("patch") or ""))
        prompt = f"# GitHub Issue ({iid} — {repo})\n\n{problem}\n"
        if hints:
            prompt += f"\n## Additional Context\n{hints}\n"
        tasks.append(
            EvalTask(
                task_id=iid,
                dataset="swebench-verified",
                prompt=prompt,
                repo_url=f"https://github.com/{repo}.git",
                base_commit=base_commit,
                metadata={
                    "instance_id": iid,
                    "repo": repo,
                    "base_commit": base_commit,
                    "version": row.get("version"),
                    "golden_files": golden_files,
                },
            )
        )
    return tasks


def ensure_repo_mirror(
    repo: str,
    *,
    mirror_dir: Path = DEFAULT_REPO_MIRROR_DIR,
    repo_url: str | None = None,
) -> Path:
    """维护本地 bare git 镜像缓存，避免同一仓库的多个 SWE-bench 题反复从远程 clone。"""

    mirror_dir.mkdir(parents=True, exist_ok=True)
    safe_name = repo.replace("/", "__") + ".git"
    target = mirror_dir / safe_name
    url = repo_url or f"https://github.com/{repo}.git"
    if not target.exists():
        subprocess.run(["git", "clone", "--mirror", url, str(target)], check=True)
    return target


def prepare_swebench_repo(
    task: EvalTask,
    dest_dir: Path,
    *,
    mirror_dir: Path = DEFAULT_REPO_MIRROR_DIR,
) -> None:
    """从本地镜像克隆目标仓库并精准检出 ``base_commit``。"""

    repo = str(task.metadata["repo"])
    base_commit = str(task.base_commit or task.metadata["base_commit"])
    mirror = ensure_repo_mirror(repo, mirror_dir=mirror_dir, repo_url=task.repo_url)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    subprocess.run(["git", "clone", "-q", str(mirror), str(dest_dir)], check=True)
    checkout = subprocess.run(
        ["git", "checkout", "-q", "--detach", base_commit],
        cwd=dest_dir,
        check=False,
    )
    if checkout.returncode != 0:
        subprocess.run(["git", "fetch", "-q", "origin", base_commit], cwd=dest_dir, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", base_commit], cwd=dest_dir, check=True)


def swebench_docker_image(
    instance_id: str,
    *,
    image_prefix: str = DEFAULT_SWEBENCH_IMAGE_PREFIX,
) -> str:
    """将 SWE-bench ``instance_id`` 映射到官方预构建 Docker 镜像名。"""

    slug = instance_id.strip().lower().replace("__", "_1776_")
    return f"{image_prefix}{slug}:latest"


def ensure_swebench_image(instance_id: str) -> str:
    """确认本机已缓存目标 SWE-bench 官方镜像，缺失时自动 ``docker pull``。"""

    image = swebench_docker_image(instance_id)
    inspect = subprocess.run(
        ["docker", "image", "inspect", image],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if inspect.returncode != 0:
        print(f"    Pulling official SWE-bench image {image} ...", flush=True)
        subprocess.run(["docker", "pull", image], check=True)
    return image


def prepare_swebench_repo_from_docker(task: EvalTask, dest_dir: Path) -> None:
    """直接从官方 SWE-bench 容器导出 ``/testbed``（含精确 base_commit 与预构建元数据）。"""

    image = ensure_swebench_image(task.task_id)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    uid, gid = os.getuid(), os.getgid()
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{dest_dir}:/out",
            image,
            "bash",
            "-lc",
            f"cp -a /testbed/. /out/ && chown -R {uid}:{gid} /out",
        ],
        check=True,
    )


def _render_testbed_shim(
    *,
    repo_dir: Path,
    container_name: str,
    tool_name: str,
    uid: int,
    gid: int,
) -> str:
    q_repo = shlex.quote(str(repo_dir))
    q_cid = shlex.quote(container_name)
    q_bin = shlex.quote(f"{_TESTBED_BIN_DIR}/{tool_name}")
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"HOST_REPO={q_repo}\n"
        'CUR="$(pwd -P)"\n'
        'if [[ "$CUR" == "$HOST_REPO" ]]; then\n'
        '  WORKDIR="/testbed"\n'
        'elif [[ "$CUR" == "$HOST_REPO/"* ]]; then\n'
        '  WORKDIR="/testbed/${CUR#"$HOST_REPO/"}"\n'
        "else\n"
        '  WORKDIR="/testbed"\n'
        "fi\n"
        f'exec docker exec -i -u "{uid}:{gid}" -w "$WORKDIR" '
        f"-e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 {q_cid} {q_bin} \"$@\"\n"
    )


@contextlib.contextmanager
def swebench_docker_testbed(
    task: EvalTask,
    repo_dir: Path,
    tmp_root: Path,
) -> Iterator[Mapping[str, str]]:
    """启动单题官方 SWE-bench 容器并生成 ``PATH`` 桥接层，零侵入提供原汁原味 testbed 环境。"""

    image = ensure_swebench_image(task.task_id)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in task.task_id.lower())[:36]
    container_name = f"agentdesk-swebench-{safe}-{uuid.uuid4().hex[:8]}"
    uid, gid = os.getuid(), os.getgid()

    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            container_name,
            "-v",
            f"{repo_dir}:/testbed",
            "-v",
            f"{repo_dir}:{repo_dir}",
            "-w",
            "/testbed",
            image,
            "sleep",
            "infinity",
        ],
        stdout=subprocess.DEVNULL,
        check=True,
    )
    try:
        probe = subprocess.check_output(
            [
                "docker",
                "exec",
                container_name,
                "bash",
                "-lc",
                " ".join(
                    f"[ -x {_TESTBED_BIN_DIR}/{tool} ] && echo {tool};"
                    for tool in _TESTBED_SHIM_TOOLS
                )
                + " true",
            ],
            text=True,
        )
        available = [line.strip() for line in probe.splitlines() if line.strip()]
        if not available:
            available = ["python", "python3", "pytest"]

        shim_dir = tmp_root / "testbed_bin"
        shim_dir.mkdir(parents=True, exist_ok=True)
        for tool in available:
            shim_path = shim_dir / tool
            shim_path.write_text(
                _render_testbed_shim(
                    repo_dir=repo_dir,
                    container_name=container_name,
                    tool_name=tool,
                    uid=uid,
                    gid=gid,
                ),
                encoding="utf-8",
            )
            shim_path.chmod(shim_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        existing_path = os.environ.get("PATH", "")
        new_path = f"{shim_dir}{os.pathsep}{existing_path}" if existing_path else str(shim_dir)
        yield {"PATH": new_path}
    finally:
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def run_swebench_benchmark(
    tasks: Sequence[EvalTask],
    *,
    run_id: str,
    run_dir: Path,
    budget: EvalBudget,
    model_id: str | None = None,
    model_section: Mapping[str, Any] | None = None,
    mirror_dir: Path = DEFAULT_REPO_MIRROR_DIR,
    repeat_index: int = 0,
    use_docker_testbed: bool = True,
    agent_backend: str = "agentdesk",
) -> tuple[list[TaskRunArtifacts], Path]:
    """执行 SWE-bench 题集并写出官方判分器可直接消费的 ``predictions.jsonl``。"""

    if agent_backend not in ("agentdesk", "pi"):
        raise ValueError(f"Unsupported agent_backend: {agent_backend!r}")

    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    results_jsonl = run_dir / "results.jsonl"
    manifest_path = run_dir / "task_manifest.json"
    manifest_path.write_text(
        json.dumps([t.task_id for t in tasks], indent=2) + "\n",
        encoding="utf-8",
    )

    runner_fn = run_pi_task if agent_backend == "pi" else run_task
    artifacts_list: list[TaskRunArtifacts] = []
    for idx, task in enumerate(tasks, 1):
        print(f"[{idx}/{len(tasks)}] Running {task.task_id} ({agent_backend}) ...", flush=True)
        if use_docker_testbed:
            prep_repo = prepare_swebench_repo_from_docker
            prep_runtime = swebench_docker_testbed
        else:
            prep_repo = lambda t, d: prepare_swebench_repo(t, d, mirror_dir=mirror_dir)  # noqa: E731
            prep_runtime = None
        art = runner_fn(
            task,
            run_id=run_id,
            run_dir=run_dir,
            budget=budget,
            model_id=model_id,
            model_section=model_section,
            repeat_index=repeat_index,
            prepare_repo=prep_repo,
            prepare_runtime=prep_runtime,
        )
        artifacts_list.append(art)

        pred = {
            "instance_id": task.task_id,
            "model_name_or_path": f"{agent_backend}:{art.record.model_id or 'default'}",
            "model_patch": art.patch,
        }
        with predictions_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(pred, ensure_ascii=False) + "\n")
        with results_jsonl.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(art.record.to_dict(), ensure_ascii=False) + "\n")

        rec = art.record
        patch_flag = f"+{rec.patch_lines_added}/-{rec.patch_lines_removed}"
        loc_flag = (
            f" | loc={rec.file_localization_recall:.2f}/{rec.file_localization_precision:.2f}"
            if rec.file_localization_recall is not None
            and rec.file_localization_precision is not None
            else ""
        )
        tok_flag = f" | tok={rec.total_tokens:,}" if rec.total_tokens is not None else ""
        print(
            f"    -> {rec.execution_status} | patch={patch_flag}{loc_flag}{tok_flag} "
            f"| wall={rec.wall_time_seconds:.1f}s "
            f"(start={rec.startup_seconds:.1f}s llm={rec.llm_wait_seconds:.1f}s "
            f"tool={rec.tool_exec_seconds:.1f}s ovh={rec.framework_overhead_seconds:.1f}s) "
            f"| calls={rec.model_calls} tools={rec.tool_calls_total} err={rec.tool_errors_total}",
            flush=True,
        )

    return artifacts_list, predictions_path


def merge_swebench_report(run_dir: Path, report_path: Path) -> list[EvalRecord]:
    """把官方 ``swebench.harness.run_evaluation`` 产出的报告 JSON 回填到 ``results.jsonl``。"""

    report = json.loads(report_path.read_text(encoding="utf-8"))
    resolved = set(report.get("resolved_ids") or ())
    unresolved = set(report.get("unresolved_ids") or ())
    errored = set(report.get("error_ids") or ())

    results_jsonl = run_dir / "results.jsonl"
    if not results_jsonl.is_file():
        raise FileNotFoundError(f"results.jsonl not found in {run_dir}")

    updated: list[EvalRecord] = []
    for line in results_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = EvalRecord.from_dict(json.loads(line))
        if rec.task_id in resolved:
            rec.grading_status = "passed"
            rec.success = rec.execution_status == "completed"
        elif rec.task_id in unresolved:
            rec.grading_status = "failed"
            rec.success = False
        elif rec.task_id in errored:
            rec.grading_status = "grader_error"
            rec.success = False
        updated.append(rec)

        per_task_file = run_dir / rec.task_id.replace("/", "__") / "result.json"
        if per_task_file.is_file():
            per_task_file.write_text(
                json.dumps(rec.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

    with results_jsonl.open("w", encoding="utf-8") as fp:
        for rec in updated:
            fp.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return updated


__all__ = [
    "DEFAULT_REPO_MIRROR_DIR",
    "DEFAULT_SWEBENCH_CACHE_FILE",
    "DEFAULT_SWEBENCH_DATASET",
    "DEFAULT_SWEBENCH_IMAGE_PREFIX",
    "LIGHTWEIGHT_PYTHON_REPOS",
    "ensure_repo_mirror",
    "ensure_swebench_image",
    "load_swebench_rows",
    "merge_swebench_report",
    "prepare_swebench_repo",
    "prepare_swebench_repo_from_docker",
    "pull_swebench_verified",
    "run_swebench_benchmark",
    "select_swebench_tasks",
    "swebench_docker_image",
    "swebench_docker_testbed",
]
