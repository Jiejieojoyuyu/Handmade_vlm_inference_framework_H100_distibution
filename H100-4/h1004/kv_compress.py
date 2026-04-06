from __future__ import annotations

import math

import torch

from .distributed import ParallelContext
from .paged_kv import PagedKVCache


class KVCompressionController:
    def __init__(
        self,
        *,
        max_seq_len: int,
        budget: int,
        sink_size: int,
        recent_size: int,
        check_interval: int,
    ):
        self.max_seq_len = max_seq_len
        self.budget = budget
        self.sink_size = sink_size
        self.recent_size = recent_size
        self.check_interval = check_interval
        self._scores: dict[int, torch.Tensor] = {}
        self.events = 0
        self.tokens_saved = 0

    def reset_slot(self, slot_id: int) -> None:
        self._scores.pop(slot_id, None)

    def accumulate(self, slot_id: int, scores: torch.Tensor) -> None:
        scores = scores.float()
        if slot_id not in self._scores:
            self._scores[slot_id] = scores.clone()
        else:
            old = self._scores[slot_id]
            if old.shape[0] < scores.shape[0]:
                padded = torch.zeros_like(scores)
                padded[: old.shape[0]] = old
                old = padded
                self._scores[slot_id] = old
            old[: scores.shape[0]].add_(scores)

    def should_compress(self, seq_len: int) -> bool:
        return seq_len > self.max_seq_len

    def should_check_decode(self, output_tokens: int, seq_len: int) -> bool:
        if self.check_interval <= 0:
            return False
        return seq_len > self.max_seq_len and output_tokens > 0 and output_tokens % self.check_interval == 0

    def compress_slot(
        self,
        slot_id: int,
        *,
        kv_cache: PagedKVCache,
        parallel_ctx: ParallelContext,
    ) -> int:
        slot = kv_cache.slots[slot_id]
        seq_len = slot.seq_len
        if seq_len <= self.max_seq_len:
            return seq_len

        local_scores = self._scores.get(slot_id)
        if local_scores is None:
            local_scores = torch.zeros(seq_len, dtype=torch.float32, device=kv_cache.device)
        elif local_scores.shape[0] < seq_len:
            padded = torch.zeros(seq_len, dtype=torch.float32, device=kv_cache.device)
            padded[: local_scores.shape[0]] = local_scores
            local_scores = padded
        else:
            local_scores = local_scores[:seq_len].clone()

        if parallel_ctx.distributed:
            parallel_ctx.all_reduce_sum_(local_scores)

        if parallel_ctx.is_rank0:
            keep_positions = self._select_positions(seq_len, local_scores)
            keep_tensor = torch.tensor(keep_positions, dtype=torch.int32, device=kv_cache.device)
            meta = torch.tensor([keep_tensor.numel()], dtype=torch.int32, device=kv_cache.device)
        else:
            meta = torch.zeros(1, dtype=torch.int32, device=kv_cache.device)
            keep_tensor = torch.empty(self.budget, dtype=torch.int32, device=kv_cache.device)

        if parallel_ctx.distributed:
            parallel_ctx.broadcast_tensor_(meta, src=0)
            keep_len = int(meta.item())
            if parallel_ctx.is_rank0:
                padded = torch.zeros(keep_len, dtype=torch.int32, device=kv_cache.device)
                padded[:keep_len] = keep_tensor
                keep_tensor = padded
            else:
                keep_tensor = torch.empty(keep_len, dtype=torch.int32, device=kv_cache.device)
            parallel_ctx.broadcast_tensor_(keep_tensor, src=0)
        keep_positions = keep_tensor.tolist()

        for layer_idx in range(kv_cache.num_layers):
            _compact_layer_kv(
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                slot_id=slot_id,
                keep_positions=keep_positions,
            )

        keep_count = len(keep_positions)
        new_block_count = math.ceil(keep_count / kv_cache.block_size)
        old_block_count = len(slot.block_table)
        if old_block_count > new_block_count:
            extra = slot.block_table[new_block_count:]
            kv_cache.allocator.free(extra)
            slot.block_table = slot.block_table[:new_block_count]
        slot.seq_len = keep_count
        self.events += 1
        self.tokens_saved += seq_len - keep_count
        self._scores.pop(slot_id, None)
        return keep_count

    def _select_positions(self, seq_len: int, scores: torch.Tensor) -> list[int]:
        sink_size = min(self.sink_size, seq_len)
        recent_size = min(self.recent_size, seq_len)
        sink = set(range(sink_size))
        recent = set(range(seq_len - recent_size, seq_len))
        fixed = sink | recent
        middle = list(range(sink_size, seq_len - recent_size))
        hitter_budget = self.budget - len(fixed)
        if hitter_budget <= 0 or not middle:
            return sorted(fixed)
        if hitter_budget >= len(middle):
            hitter = set(middle)
        else:
            mid_scores = scores[middle]
            _, top_idx = mid_scores.topk(hitter_budget)
            hitter = {middle[i] for i in top_idx.tolist()}
        return sorted(fixed | hitter)


def _compact_layer_kv(
    *,
    kv_cache: PagedKVCache,
    layer_idx: int,
    slot_id: int,
    keep_positions: list[int],
) -> None:
    slot = kv_cache.slots[slot_id]
    block_table = slot.block_table
    block_size = kv_cache.block_size
    keep_count = len(keep_positions)
    if keep_count == 0:
        return

    layer_cache = kv_cache.data[layer_idx]
    device = kv_cache.device
    src_phys = torch.tensor(
        [block_table[p // block_size] for p in keep_positions],
        dtype=torch.long,
        device=device,
    )
    offs_t = torch.tensor(
        [p % block_size for p in keep_positions],
        dtype=torch.long,
        device=device,
    )
    src_blocks = layer_cache[src_phys]
    offs_expanded = offs_t.view(keep_count, 1, 1, 1).expand(
        keep_count, 2, kv_cache.local_num_kv_heads, kv_cache.head_dim
    )
    gathered = src_blocks.gather(3, offs_expanded.unsqueeze(3)).squeeze(3)

    dest_groups: dict[int, tuple[list[int], list[int]]] = {}
    for new_pos in range(keep_count):
        dst_phys = block_table[new_pos // block_size]
        dst_off = new_pos % block_size
        dest_groups.setdefault(dst_phys, ([], []))
        dest_groups[dst_phys][0].append(dst_off)
        dest_groups[dst_phys][1].append(new_pos)

    for dst_phys, (offs_list, row_list) in dest_groups.items():
        n = len(offs_list)
        offs = torch.tensor(offs_list, dtype=torch.long, device=device)
        src = gathered[row_list].permute(1, 2, 0, 3)
        index = offs[None, None, :, None].expand(2, kv_cache.local_num_kv_heads, n, kv_cache.head_dim)
        layer_cache[dst_phys].scatter_(2, index, src)
