from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.service import build_app


class _DummyScheduler:
    def health(self):
        return {"pending": 0, "active": 0, "num_free_blocks": 32, "num_blocks": 32}

    def submit(self, **_kwargs):
        raise RuntimeError("not used in UI route tests")


class _DummyMetrics:
    def render(self):
        return b"", "text/plain"


class ServiceUiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.app = build_app(
            scheduler=_DummyScheduler(),
            metrics=_DummyMetrics(),
            request_timeout_sec=60.0,
        )
        self.client = TestClient(self.app)

    def test_root_serves_chat_ui(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("H100-4 Chat Console", response.text)
        self.assertIn('_ui/chat.js', response.text)
        self.assertIn("Stop Strings", response.text)

    def test_static_assets_are_served(self) -> None:
        response = self.client.get("/_ui/chat.js")
        self.assertEqual(response.status_code, 200)
        self.assertIn("submitPrompt", response.text)
        self.assertIn("stop_strings", response.text)


if __name__ == "__main__":
    unittest.main()
