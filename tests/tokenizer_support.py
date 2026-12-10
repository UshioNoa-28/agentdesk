"""测试使用的 token 计数支撑。

生产计数器无 per-test 状态（rank 文件按编码名进程级缓存），因此策略测试直接复用它，
不维护会漂移的测试替身。
"""

from __future__ import annotations

from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.infrastructure.tokenizer import BpeTokenCounter


def budget_token_counter() -> BpeTokenCounter:
    """返回上下文策略测试使用的计数器。"""

    return BpeTokenCounter()


def budget_token_service() -> TokenCounterService:
    """返回使用生产计数器的 token 应用服务。"""

    return TokenCounterService(budget_token_counter())


__all__ = ["budget_token_counter", "budget_token_service"]
