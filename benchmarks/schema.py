"""评估任务、预算、运行轨迹与评分结果的数据结构。"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

ExecutionStatus = Literal[
    "completed",
    "budget_exceeded",
    "agent_error",
    "infrastructure_error",
]
GradingStatus = Literal["passed", "failed", "grader_error", "not_run"]


@dataclass(frozen=True, slots=True)
class EvalBudget:
    """单题运行的资源边界。"""

    wall_time_seconds: float = 600.0
    max_turns: int = 100
    sandbox_mode: Literal["default", "bypass"] = "default"
    sandbox_network: bool = False
    permission_policy: Literal["reject", "allow"] = "reject"
    allowed_tools: tuple[str, ...] | None = None
    extra_hooks: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class EvalTask:
    """一道与具体基准解耦的通用代码任务描述。"""

    task_id: str
    dataset: str
    prompt: str
    repo_source: Path | None = None
    repo_url: str | None = None
    base_commit: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GradeResult:
    """独立判分器给出的确定性结论（与执行状态严格分离）。"""

    grading_status: GradingStatus = "not_run"
    passed_tests: int = 0
    failed_tests: int = 0
    fail_to_pass_passed: int = 0
    fail_to_pass_total: int = 0
    pass_to_pass_passed: int = 0
    pass_to_pass_total: int = 0
    notes: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EvalRecord:
    """单题执行与评分的完整结构化记录（写入 ``result.json`` 与 ``results.jsonl``）。"""

    schema_version: int = 1
    run_id: str = ""
    dataset: str = ""
    task_id: str = ""
    repeat_index: int = 0
    agent_revision: str = ""
    config_sha256: str = ""
    model_id: str = ""
    sandbox_mode: str = "default"
    execution_status: ExecutionStatus = "completed"
    grading_status: GradingStatus = "not_run"
    success: bool = False
    wall_time_seconds: float = 0.0
    startup_seconds: float = 0.0
    llm_wait_seconds: float = 0.0
    tool_exec_seconds: float = 0.0
    framework_overhead_seconds: float = 0.0
    model_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    usage_complete: bool = False
    subagent_count: int = 0
    compaction_count: int = 0
    tool_calls_total: int = 0
    tool_errors_total: int = 0
    per_tool_stats: dict[str, dict[str, int]] = field(default_factory=dict)
    tool_error_codes: dict[str, int] = field(default_factory=dict)
    permission_requests: int = 0
    ask_user_requests: int = 0
    patch_non_empty: bool = False
    patch_lines_added: int = 0
    patch_lines_removed: int = 0
    patch_sha256: str = ""
    golden_files: list[str] = field(default_factory=list)
    patch_files: list[str] = field(default_factory=list)
    file_localization_recall: float | None = None
    file_localization_precision: float | None = None
    file_localization_exact: bool | None = None
    error_message: str | None = None
    failure_category: str | None = None
    grade_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EvalRecord:
        known = set(cls.__dataclass_fields__)
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


def current_git_revision(repo_root: Path) -> str:
    """获取当前 AgentDesk 仓库 HEAD commit（附带 dirty 标记）。"""

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=10", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"{sha}-dirty" if status else sha
    except Exception:
        return "unknown"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def redacted_config_hash(settings_doc: Mapping[str, Any], *, model_id: str) -> str:
    """对评估配置做去密哈希，确保日志与结果不泄露任何 api_key。"""

    sanitized: dict[str, Any] = {
        "model_id": model_id,
        "sandbox": settings_doc.get("sandbox"),
        "memory": settings_doc.get("memory"),
        "hooks": settings_doc.get("hooks"),
    }
    models = settings_doc.get("model")
    if isinstance(models, Mapping) and model_id in models and isinstance(models[model_id], Mapping):
        entry = {k: v for k, v in models[model_id].items() if k != "api_key"}
        sanitized["model_profile"] = entry
    blob = json.dumps(sanitized, sort_keys=True, ensure_ascii=False, default=str)
    return sha256_text(blob)


__all__ = [
    "EvalBudget",
    "EvalRecord",
    "EvalTask",
    "ExecutionStatus",
    "GradeResult",
    "GradingStatus",
    "current_git_revision",
    "redacted_config_hash",
    "sha256_text",
]
