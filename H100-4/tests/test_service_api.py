from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.service import build_app


class _DummyHandle:
    def __init__(self) -> None:
        self.events = queue.Queue()
        self.done = threading.Event()
        self.done.set()
        self.result = {
            "request_id": "req-0",
            "output_text": "ok",
            "finish_reason": "length",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "metrics": {"ttft_ms": 1.0, "service_latency_ms": 1.0, "decode_tps": 1.0},
        }

    def wait(self, timeout: float | None = None) -> dict:
        return self.result


class _DummyScheduler:
    def __init__(self) -> None:
        self.last_submit_kwargs: dict | None = None

    def health(self):
        return {"pending": 0, "active": 0, "num_free_blocks": 32, "num_blocks": 32}

    def submit(self, **kwargs):
        self.last_submit_kwargs = kwargs
        return _DummyHandle()


class _DummyMetrics:
    def render(self):
        return b"", "text/plain"


class ServiceApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.scheduler = _DummyScheduler()
        self.app = build_app(
            scheduler=self.scheduler,
            metrics=_DummyMetrics(),
            request_timeout_sec=60.0,
        )
        self.client = TestClient(self.app)

    def test_generate_accepts_stop_strings(self) -> None:
        response = self.client.post(
            "/v1/generate",
            json={
                "prompt": "hello",
                "max_new_tokens": 8,
                "stream": False,
                "use_chat_template": True,
                "stop_token_ids": [1, 2],
                "stop_strings": ["用户：", "assistant:"],
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
            },
        )
        self.assertEqual(response.status_code, 200)
        assert self.scheduler.last_submit_kwargs is not None
        self.assertEqual(self.scheduler.last_submit_kwargs["stop_strings"], ["用户：", "assistant:"])


if __name__ == "__main__":
    unittest.main()
