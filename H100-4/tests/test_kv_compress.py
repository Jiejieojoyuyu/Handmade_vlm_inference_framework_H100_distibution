from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.distributed import ParallelContext
from h1004.kv_compress import KVCompressionController
from h1004.paged_kv import PagedKVCache


class KVCompressTest(unittest.TestCase):
    def test_compress_slot_reduces_length(self) -> None:
        cache = PagedKVCache(
            num_layers=1,
            num_blocks=8,
            local_num_kv_heads=1,
            head_dim=2,
            block_size=2,
            max_slots=1,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        ctx = ParallelContext(
            rank=0,
            local_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            backend="gloo",
        )
        slot_id = cache.acquire_slot()
        cache.ensure_blocks_for(slot_id, 6)
        values = torch.arange(6 * 1 * 2, dtype=torch.float32).view(6, 1, 2)
        cache.write_prefill_tokens(0, slot_id, values, values + 100, start_pos=0)
        cache.slots[slot_id].seq_len = 6

        compressor = KVCompressionController(
            max_seq_len=4,
            budget=4,
            sink_size=1,
            recent_size=1,
            check_interval=2,
        )
        compressor.accumulate(slot_id, torch.tensor([0.1, 0.9, 0.8, 0.2, 0.3, 0.4]))
        new_len = compressor.compress_slot(slot_id, kv_cache=cache, parallel_ctx=ctx)
        self.assertEqual(new_len, 4)
        self.assertEqual(cache.slots[slot_id].seq_len, 4)


if __name__ == "__main__":
    unittest.main()
