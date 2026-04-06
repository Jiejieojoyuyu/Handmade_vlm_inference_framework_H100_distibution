from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from .distributed import ParallelContext
from .weights import split_even


@dataclass(slots=True)
class VocabShard:
    start: int
    end: int

    @property
    def size(self) -> int:
        return self.end - self.start


def split_vocab_range(vocab_size: int, rank: int, world_size: int) -> VocabShard:
    start, end = split_even(vocab_size, rank, world_size)
    return VocabShard(start=start, end=end)


class RMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return x * self.weight


class HeadDimRMSNorm(RMSNorm):
    pass


class OffsetRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.to(dtype=x.dtype)


class OffsetHeadDimRMSNorm(OffsetRMSNorm):
    pass


class ColumnParallelLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.out_features = self.weight.shape[0]
        self.in_features = self.weight.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        parallel_ctx: ParallelContext,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.parallel_ctx = parallel_ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, None)
        if self.parallel_ctx.tp_distributed:
            dist.all_reduce(out, op=dist.ReduceOp.SUM, group=self.parallel_ctx.tp_group)
        if self.bias is not None:
            out = out + self.bias
        return out


class VocabParallelEmbedding(nn.Module):
    def __init__(self, weight: torch.Tensor, shard: VocabShard, parallel_ctx: ParallelContext):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.shard = shard
        self.parallel_ctx = parallel_ctx
        self.embedding_dim = self.weight.shape[1]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        local_ids = input_ids - self.shard.start
        mask = (input_ids < self.shard.start) | (input_ids >= self.shard.end)
        safe_ids = local_ids.clamp(min=0, max=max(self.shard.size - 1, 0))
        embedded = F.embedding(safe_ids, self.weight)
        embedded.masked_fill_(mask.unsqueeze(-1), 0)
        if self.parallel_ctx.tp_distributed:
            dist.all_reduce(embedded, op=dist.ReduceOp.SUM, group=self.parallel_ctx.tp_group)
        return embedded


class VocabParallelLMHead(nn.Module):
    def __init__(self, weight: torch.Tensor, shard: VocabShard, parallel_ctx: ParallelContext):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.shard = shard
        self.parallel_ctx = parallel_ctx

    def forward_local(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.weight)

    def greedy(self, hidden: torch.Tensor) -> torch.Tensor:
        local_logits = self.forward_local(hidden)
        local_scores, local_pos = local_logits.max(dim=-1)
        local_ids = local_pos + self.shard.start
        if not self.parallel_ctx.tp_distributed:
            return local_ids

        gather_scores = [torch.empty_like(local_scores) for _ in range(self.parallel_ctx.tp_size)]
        gather_ids = [torch.empty_like(local_ids) for _ in range(self.parallel_ctx.tp_size)]
        dist.all_gather(gather_scores, local_scores, group=self.parallel_ctx.tp_group)
        dist.all_gather(gather_ids, local_ids, group=self.parallel_ctx.tp_group)
        stacked_scores = torch.stack(gather_scores, dim=0)
        stacked_ids = torch.stack(gather_ids, dim=0)
        best_rank = stacked_scores.argmax(dim=0)
        best_ids = stacked_ids.gather(0, best_rank.unsqueeze(0)).squeeze(0)
        return best_ids
