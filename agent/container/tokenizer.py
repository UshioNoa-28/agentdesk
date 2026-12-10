"""Token 计数 Provider。"""

from __future__ import annotations

import os

from dishka import Provider, Scope, provide

from agent.core.application.ports.model import TokenCounter
from agent.core.application.services.token_counter_service import TokenCounterService
from agent.core.infrastructure.tokenizer import BpeTokenCounter

DEFAULT_ENCODING = "o200k_base"
ENCODING_ENV_VAR = "AGENTDESK_TOKEN_ENCODING"

# 网关转发的模型名（gpt-6-astra、claude-opus-5-5 之类）不在 tiktoken 的编码映射表里，
# 没有任何本地依据能逐模型推断编码，因此这里固定一个值并允许部署覆盖，而不是猜。
# 已知代价：对 claude 系请求，本估算会偏离真实计数；它仍满足水位用途需要的单调与可比较。
# 真实用量一律走 provider usage 上报，不经过这里。


class TokenizerProvider(Provider):
    """把 token 计数器适配为 Agent 消息预算服务。"""

    @provide(scope=Scope.APP)
    def provide_token_counter(self) -> TokenCounter:
        """创建进程级计数器；rank 文件在构造时载入，装配即失败优于请求时才发现。"""

        return BpeTokenCounter(os.environ.get(ENCODING_ENV_VAR, DEFAULT_ENCODING))

    @provide(scope=Scope.APP)
    def provide_token_counter_service(
        self,
        counter: TokenCounter,
    ) -> TokenCounterService:
        """把计数器适配为 Agent 消息预算服务。"""

        return TokenCounterService(counter)


__all__ = ["DEFAULT_ENCODING", "ENCODING_ENV_VAR", "TokenizerProvider"]
