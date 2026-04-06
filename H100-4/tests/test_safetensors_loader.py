from __future__ import annotations

import unittest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.weights import SafetensorIndex


class SafetensorsLoaderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.index = SafetensorIndex("/home/jiejieojoyuyu/chuangzhi_project/model")

    def test_embed_slice_matches_full_tensor(self) -> None:
        full = self.index.load_full("model.embed_tokens.weight")
        shard, meta = self.index.load_sharded(
            "model.embed_tokens.weight",
            dim=0,
            rank=0,
            world_size=2,
        )
        self.assertEqual(shard.shape[0], meta.size)
        self.assertTrue((shard == full[meta.start : meta.end]).all().item())


if __name__ == "__main__":
    unittest.main()
