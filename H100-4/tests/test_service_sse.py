from __future__ import annotations

import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.scheduler import sse_event_lines


class ServiceSSETest(unittest.TestCase):
    def test_sse_event_line_format(self) -> None:
        event = {"event": "token", "token_id": 1, "text": "A", "generated_tokens": 3}
        payload = sse_event_lines(event)
        self.assertIn("event: token", payload)
        self.assertIn('"token_id": 1', payload)
        self.assertTrue(payload.endswith("\n\n"))


if __name__ == "__main__":
    unittest.main()
