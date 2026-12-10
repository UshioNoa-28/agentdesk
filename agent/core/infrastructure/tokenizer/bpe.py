"""基于 BPE 的 token 计数与预算截断。

这个数只服务一件事：上下文预算水位。它数的是**客户端可见的文本**，因此永远不等于
provider 返回的计费 ``input_tokens``——后者是服务端渲染完聊天模板、注入工具 schema
与指令之后的结果。本实现只要求单调和可比较，用来让压缩触发点不随文本的语言构成漂移；
真实用量一律取 provider 的 usage，绝不让估算值进入账本。

编码名必须由装配处显式给定：``cl100k_base`` 与 ``o200k_base`` 对中文混排文本能差两成，
靠模型名去猜编码会把这偏差藏起来。
"""

from __future__ import annotations

import tiktoken

from agent.core.application.ports.model.tokenizer import TokenCounter

TRUNCATION_HEAD_RATIO = 0.75
MIN_RETAINED_TOKENS = 1


class BpeTokenCounter(TokenCounter):
    """``TokenCounter`` 端口的 BPE 实现：精确计数与按 token 预算截断。"""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)
        self.encoding_name = encoding_name

    def count_text(self, content: str) -> int:
        """返回文本的 token 数；空文本返回 0。

        ``disallowed_special=()`` 不能省：工具输出里可能原样出现类似 ``<|end|>``
        的专用 token 字面量，默认行为会直接抛错。
        """

        if not content:
            return 0
        return len(self._encode(content))

    def truncate_text(self, content: str, max_tokens: int, *, marker: str) -> str:
        """按 token 预算保留文本头尾（75% 头 + 25% 尾），中间插入 marker。"""

        if max_tokens <= 0:
            return ""

        tokens = self._encode(content)
        if len(tokens) <= max_tokens:
            return content

        marker_tokens = self._encode(marker)
        if len(marker_tokens) >= max_tokens:
            return self._decode(marker_tokens[:max_tokens])

        available = max_tokens - len(marker_tokens)
        head_tokens = max(MIN_RETAINED_TOKENS, int(available * TRUNCATION_HEAD_RATIO))
        head = tokens[:head_tokens]
        # tail 用剩余预算而不是名义份额：各段独立取整会让拼接后的总数超出 max_tokens。
        tail_tokens = max(MIN_RETAINED_TOKENS, max_tokens - len(head) - len(marker_tokens))
        tail = tokens[len(tokens) - tail_tokens :]
        return f"{self._decode(head)}{marker}{self._decode(tail)}"

    def _encode(self, content: str) -> list[int]:
        return self._encoding.encode(content, disallowed_special=())

    def _decode(self, tokens: list[int]) -> str:
        return self._encoding.decode(tokens) if tokens else ""
