from __future__ import annotations

import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.config import load_app_config


class ConfigTest(unittest.TestCase):
    def test_load_local_config(self) -> None:
        cfg = load_app_config(
            "/home/jiejieojoyuyu/chuangzhi_project/H100-4/configs/qwen2_1.5b_local.yaml"
        )
        self.assertEqual(cfg.distributed.tp_size, 1)
        self.assertEqual(cfg.distributed.ep_size, 1)
        self.assertTrue(Path(cfg.model.path).is_absolute())
        self.assertEqual(cfg.kv_cache.block_size, 16)

    def test_load_latency_config(self) -> None:
        cfg = load_app_config(
            "/home/jiejieojoyuyu/chuangzhi_project/H100-4/configs/qwen3_122b_4xh100_latency.yaml"
        )
        self.assertEqual(cfg.distributed.tp_size, 2)
        self.assertEqual(cfg.distributed.ep_size, 2)
        self.assertFalse(cfg.kv_cache.compression.enable)
        self.assertEqual(cfg.scheduler.prefill_chunk_size, 0)


if __name__ == "__main__":
    unittest.main()
