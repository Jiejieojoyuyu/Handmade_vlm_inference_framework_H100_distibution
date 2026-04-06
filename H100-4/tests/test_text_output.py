from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.scheduler import consume_stream_text, normalize_stop_strings, sanitize_output_text


class TextOutputControlTest(unittest.TestCase):
    def test_normalize_stop_strings_deduplicates_and_trims(self) -> None:
        normalized = normalize_stop_strings([" 用户： ", "", "用户：", "assistant:"])
        self.assertEqual(normalized, ("用户：", "assistant:"))

    def test_consume_stream_text_handles_cross_token_stop_string(self) -> None:
        stop_strings = ("用户：",)
        emitted, remaining, matched = consume_stream_text("先回答用户", stop_strings)
        self.assertEqual(emitted, "先回答")
        self.assertEqual(remaining, "用户")
        self.assertIsNone(matched)

        emitted, remaining, matched = consume_stream_text(f"{remaining}：后续内容", stop_strings)
        self.assertEqual(emitted, "")
        self.assertEqual(remaining, "")
        self.assertEqual(matched, "用户：")

    def test_sanitize_output_text_truncates_role_marker_tail(self) -> None:
        raw = "分页注意力通过块化 KV Cache 降低碎片。\n用户：\n</think>"
        self.assertEqual(sanitize_output_text(raw), "分页注意力通过块化 KV Cache 降低碎片。")

    def test_sanitize_output_text_extracts_first_answer_from_meta_dialog(self) -> None:
        raw = "用户问：你是谁？\n助手回答：我是AI助手。\n用户问：谁是谁？\n助手回答：我是AI助手。"
        self.assertEqual(sanitize_output_text(raw), "我是AI助手。")


if __name__ == "__main__":
    unittest.main()
