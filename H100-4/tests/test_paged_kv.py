from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.paged_kv import PagedKVCache


class PagedKVTest(unittest.TestCase):
    def test_write_and_gather(self) -> None:
        cache = PagedKVCache(
            num_layers=1,
            num_blocks=8,
            local_num_kv_heads=2,
            head_dim=4,
            block_size=2,
            max_slots=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        slot_id = cache.acquire_slot()
        cache.ensure_blocks_for(slot_id, 3)
        k = torch.arange(3 * 2 * 4, dtype=torch.float32).view(3, 2, 4)
        v = k + 100
        cache.write_prefill_tokens(0, slot_id, k, v, start_pos=0)
        cache.slots[slot_id].seq_len = 3
        gathered_k, gathered_v, start = cache.gather_kv(0, slot_id)
        self.assertEqual(start, 0)
        self.assertEqual(tuple(gathered_k.shape), (2, 3, 4))
        self.assertTrue(torch.allclose(gathered_k.transpose(0, 1), k))
        self.assertTrue(torch.allclose(gathered_v.transpose(0, 1), v))

    def test_decode_metadata(self) -> None:
        cache = PagedKVCache(
            num_layers=1,
            num_blocks=8,
            local_num_kv_heads=2,
            head_dim=4,
            block_size=2,
            max_slots=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        slot_id = cache.acquire_slot()
        cache.ensure_blocks_for(slot_id, 3)
        cache.slots[slot_id].seq_len = 2
        meta = cache.build_decode_metadata([slot_id])
        self.assertEqual(int(meta.seq_lens[0].item()), 3)


if __name__ == "__main__":
    unittest.main()
