from __future__ import annotations

from unittest import TestCase

from agent.core.infrastructure.tokenizer import BpeTokenCounter

SENTINEL = "<" + "|im_end|" + ">"


class BpeTokenCounterTests(TestCase):
    """验证 BPE 计数器的输入边界，以及 token 预算截断的不变量。"""

    def setUp(self) -> None:
        self.counter = BpeTokenCounter()

    def test_empty_text_costs_nothing(self) -> None:
        self.assertEqual(0, self.counter.count_text(""))

    def test_more_content_never_costs_fewer_tokens(self) -> None:
        base = self.counter.count_text("def paginate(items, page, page_size):")
        self.assertGreater(self.counter.count_text("def paginate(items, page): ..." * 4), base)

    def test_cjk_and_latin_both_cost_tokens(self) -> None:
        """只要求两类文本都有正数代价且随长度增长，不锁定字符与 token 的倍数。"""

        self.assertGreater(self.counter.count_text("你好"), 0)
        self.assertGreater(self.counter.count_text("public static void main"), 0)
        self.assertGreater(self.counter.count_text("你好" * 20), self.counter.count_text("你好"))

    def test_provider_special_token_literals_in_tool_output_do_not_raise(self) -> None:
        """工具输出里可能原样出现专用 token 字面量，tiktoken 默认行为会抛 ValueError。"""

        for sample in (f"result {SENTINEL} tail", '{"k": v}', "def f(): return 1"):
            with self.subTest(sample=sample):
                self.assertGreater(self.counter.count_text(sample), 0)

    def test_encoding_choice_is_not_decorative(self) -> None:
        """编码名确实是输入：换编码必须改变计数，否则装配处设它没有意义。"""

        cjk = "分页函数取页取错了，请修复边界条件。" * 10
        other = BpeTokenCounter("cl100k_base").count_text(cjk)
        self.assertNotEqual(other, self.counter.count_text(cjk))

    def test_text_within_budget_is_returned_unchanged(self) -> None:
        content = "short text"
        self.assertEqual(content, self.counter.truncate_text(content, 100, marker="[cut]"))

    def test_truncation_respects_budget_and_keeps_both_ends(self) -> None:
        content = "head-" + "a" * 400 + "-tail"
        result = self.counter.truncate_text(content, 40, marker="\n...[cut]...\n")

        self.assertLessEqual(self.counter.count_text(result), 40)
        self.assertIn("[cut]", result)
        self.assertTrue(result.startswith("head-"))
        self.assertTrue(result.endswith("-tail"))

    def test_truncation_of_cjk_text_respects_budget(self) -> None:
        content = "中" * 200
        result = self.counter.truncate_text(content, 30, marker="[cut]")

        self.assertLessEqual(self.counter.count_text(result), 30)
        self.assertIn("[cut]", result)

    def test_oversized_marker_is_clipped_to_budget(self) -> None:
        marker = "x" * 100
        result = self.counter.truncate_text("y" * 100, 5, marker=marker)

        self.assertLessEqual(self.counter.count_text(result), 5)

    def test_non_positive_budget_yields_empty_text(self) -> None:
        self.assertEqual("", self.counter.truncate_text("abc", 0, marker="[cut]"))
        self.assertEqual("", self.counter.truncate_text("abc", -1, marker="[cut]"))
