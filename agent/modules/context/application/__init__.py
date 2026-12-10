"""上下文管理与压缩应用层。"""

from agent.modules.context.application.compactor import ContextCompactor
from agent.modules.context.application.history_analysis import (
    collect_tool_exchanges,
    first_exchange_end,
    latest_cold_boundary_index,
    latest_summary,
    protected_tail_start,
)
from agent.modules.context.application.hooks import ContextPreparationHook
from agent.modules.context.application.manager import ContextManager
from agent.modules.context.application.ports import (
    ContextCompactorPort,
    ContextManagerPort,
    ContextProjectorPort,
    SummaryProjectorPort,
    SummaryPromptPort,
    SystemPromptPort,
)
from agent.modules.context.application.projector import (
    MessageContextProjector,
    SummaryContextProjector,
)

__all__ = [
    "ContextCompactor",
    "ContextCompactorPort",
    "ContextManager",
    "ContextManagerPort",
    "ContextPreparationHook",
    "ContextProjectorPort",
    "MessageContextProjector",
    "SummaryContextProjector",
    "SummaryProjectorPort",
    "SummaryPromptPort",
    "SystemPromptPort",
    "collect_tool_exchanges",
    "first_exchange_end",
    "latest_cold_boundary_index",
    "latest_summary",
    "protected_tail_start",
]
