from __future__ import annotations

import unittest
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.distributed import ParallelContext
from h1004.tp_layers import ColumnParallelLinear, RowParallelLinear, VocabParallelLMHead, split_vocab_range


class TPLayersTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = ParallelContext(
            rank=0,
            local_rank=0,
            world_size=1,
            device=torch.device("cpu"),
            backend="gloo",
        )

    def test_column_parallel_linear_matches_f_linear(self) -> None:
        weight = torch.randn(6, 4)
        bias = torch.randn(6)
        module = ColumnParallelLinear(weight, bias)
        x = torch.randn(2, 4)
        self.assertTrue(torch.allclose(module(x), F.linear(x, weight, bias)))

    def test_row_parallel_linear_matches_f_linear_world1(self) -> None:
        weight = torch.randn(6, 4)
        bias = torch.randn(6)
        module = RowParallelLinear(weight, parallel_ctx=self.ctx, bias=bias)
        x = torch.randn(2, 4)
        self.assertTrue(torch.allclose(module(x), F.linear(x, weight, bias)))

    def test_vocab_parallel_lm_head_greedy(self) -> None:
        weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [3.0, 3.0]])
        shard = split_vocab_range(3, rank=0, world_size=1)
        lm_head = VocabParallelLMHead(weight, shard, self.ctx)
        hidden = torch.tensor([[0.5, 0.5]])
        token_id = lm_head.greedy(hidden)
        self.assertEqual(int(token_id.item()), 2)


if __name__ == "__main__":
    unittest.main()
