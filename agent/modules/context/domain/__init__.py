"""上下文管理与压缩领域层。"""

from agent.core.domain.exceptions import (
    ContextCompactionError,
    SummaryInputBudgetError,
    SystemPromptBudgetError,
)
from agent.modules.context.domain.budget import ContextBudget, derive_budget
from agent.modules.context.domain.compaction import CompactResult
from agent.modules.context.domain.settings import ContextSettings

__all__ = [
    "CompactResult",
    "ContextBudget",
    "ContextCompactionError",
    "ContextSettings",
    "SummaryInputBudgetError",
    "SystemPromptBudgetError",
    "derive_budget",
]
