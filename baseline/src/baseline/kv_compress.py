#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KV Cache 压缩（StreamingLLM + H2O + SnapKV 混合策略）

保留策略：
  1. Attention Sink  ：前 sink_size 个 token（无论语义，始终吸引较强注意力）
  2. Heavy Hitter    ：各层累积注意力分数最高的 token（H2O 思路）
  3. Recent Window   ：最近 recent_size 个 token（当前 decode 上下文最相关）

评分方法（SnapKV 思路）：
  每层 prefill 时，用最后 recent_size 个 query 对所有 key 计算注意力分数，
  取各层 / 各头均值后累积，作为每个 token 的全局重要性估计。

性能优化：
  - 分数张量全程留在 GPU，仅在压缩时做一次 topk（GPU 原生，无 GPU→CPU 同步）
  - KV 写回按目标物理块分组 scatter_，kernel launch 次数从 O(budget) → O(budget/block_size)

参考实现：
  - StreamingLLM : https://github.com/mit-han-lab/streaming-llm
  - H2O          : https://arxiv.org/abs/2306.14048
  - SnapKV       : https://arxiv.org/abs/2404.14469
"""

import math
import torch

from .kv_cache import KVCachePool, SequenceState, BlockAllocator


# ══════════════════════════════════════════════════════════════════════════════
# KVCompressor
# ══════════════════════════════════════════════════════════════════════════════
class KVCompressor:
    """
    在 prefill 结束后对 KV cache 执行一次性压缩。

    用法：
      1. 将 compressor 挂载到 PagedAttentionContext.kv_compressor
      2. attention.py 在每层 prefill 后调用 accumulate_attn_scores()
      3. inference.py 在整个 prefill 结束后调用 compress()
    """

    def __init__(
        self,
        max_seq_len: int = 512,   # 超过此长度时触发压缩（token 数）
        budget:      int = 256,   # 压缩后每条序列保留的 token 数
        sink_size:   int = 4,     # 始终保留的前缀 token 数（attention sink）
        recent_size: int = 32,    # 始终保留的最近 token 数
    ):
        if budget >= max_seq_len:
            raise ValueError("budget 必须小于 max_seq_len，否则永远不会触发压缩")
        if budget <= sink_size + recent_size:
            raise ValueError("budget 必须大于 sink_size + recent_size")
        self.max_seq_len  = max_seq_len
        self.budget       = budget
        self.sink_size    = sink_size
        self.recent_size  = recent_size

        # 运行时状态，每次 reset_for_batch 后重置
        # _scores 存储 GPU tensor，全程无 GPU→CPU 同步
        self._num_seqs: int = 0
        self._scores: list[torch.Tensor | None] = []

    # ── 运行时状态管理 ────────────────────────────────────────────────────────
    def reset_for_batch(self, batch_size: int) -> None:
        self._num_seqs = batch_size
        self._scores   = [None] * batch_size

    # ── 注意力分数累积（每层调用一次，全程 GPU）──────────────────────────────
    def accumulate_attn_scores(
        self,
        attn_weights: torch.Tensor,   # [bsz, num_heads, q_window, kv_len]  GPU
        prompt_lens:  list[int],
    ) -> None:
        """
        聚合当前层的注意力分数并累积到全局分数（保持在 GPU，无同步开销）。
        """
        bsz    = attn_weights.shape[0]
        kv_len = attn_weights.shape[3]

        # 在 heads 和 window 维度上取均值：[bsz, kv_len]，保留在 GPU
        scores_layer = attn_weights.mean(dim=(1, 2)).float()

        for b in range(bsz):
            actual_len = prompt_lens[b]
            # 左 padding：有效 token 位于 kv 维度末尾
            pad_offset = kv_len - actual_len
            s = scores_layer[b, pad_offset : pad_offset + actual_len]  # [actual_len] GPU

            if self._scores[b] is None:
                self._scores[b] = s.clone()
            else:
                self._scores[b].add_(s)

    # ── 触发条件 ──────────────────────────────────────────────────────────────
    def should_compress(self, prompt_lens: list[int]) -> bool:
        return any(l > self.max_seq_len for l in prompt_lens)

    # ── 压缩主入口（prefill 结束后调用）──────────────────────────────────────
    def compress(
        self,
        prompt_lens: list[int],
        seq_states:  list[SequenceState],
        kv_pool:     KVCachePool,
        allocator:   BlockAllocator,
    ) -> list[int]:
        """
        对超过 max_seq_len 的序列执行 KV cache 压缩。
        返回各序列压缩后的实际 token 数（未超长序列保持不变）。
        """
        new_lens   = list(prompt_lens)
        num_layers = kv_pool.data.shape[0]

        for b in range(self._num_seqs):
            seq_len = prompt_lens[b]
            if seq_len <= self.max_seq_len:
                continue

            scores = self._scores[b]
            if scores is None:
                continue

            # _select_positions 在 GPU 上执行 topk，返回 CPU list（一次同步）
            keep_positions = self._select_positions(seq_len, scores)
            keep_count     = len(keep_positions)

            # ── 对所有层执行 KV 数据搬移（向量化 scatter）───────────────────
            for layer_idx in range(num_layers):
                _compact_layer_kv(kv_pool, layer_idx, keep_positions, seq_states[b])

            # ── 释放多余物理块 ───────────────────────────────────────────────
            old_block_count = len(seq_states[b].block_table)
            new_block_count = math.ceil(keep_count / kv_pool.block_size)
            if old_block_count > new_block_count:
                extra_blocks = seq_states[b].block_table[new_block_count:]
                allocator.free(extra_blocks)
                seq_states[b].block_table = seq_states[b].block_table[:new_block_count]

            seq_states[b].seq_len = keep_count
            new_lens[b]           = keep_count

            print(
                f"[KVCompress] seq{b}: {seq_len} → {keep_count} tokens "
                f"({keep_count / seq_len * 100:.1f}% 保留)"
            )

        return new_lens

    # ── 位置选择（StreamingLLM + H2O，GPU topk）──────────────────────────────
    def _select_positions(self, seq_len: int, scores: torch.Tensor) -> list[int]:
        """
        选择保留的 token 位置（已排序）。scores 在 GPU 上，topk 在 GPU 执行，
        最终 .tolist() 做一次 GPU→CPU 同步。
        """
        sink_size   = min(self.sink_size,   seq_len)
        recent_size = min(self.recent_size, seq_len)

        sink_set   = set(range(sink_size))
        recent_set = set(range(seq_len - recent_size, seq_len))
        fixed_set  = sink_set | recent_set

        middle = [i for i in range(sink_size, seq_len - recent_size)]
        hitter_budget = self.budget - len(fixed_set)

        if hitter_budget > 0 and middle:
            mid_scores = scores[middle]           # 仍在 GPU
            if hitter_budget >= len(middle):
                hitter_set = set(middle)
            else:
                # GPU topk，一次 .tolist() 完成同步
                _, top_idx = mid_scores.topk(hitter_budget)
                hitter_set = {middle[i] for i in top_idx.tolist()}
        else:
            hitter_set = set()

        return sorted(fixed_set | hitter_set)


# ══════════════════════════════════════════════════════════════════════════════
# 内部工具函数
# ══════════════════════════════════════════════════════════════════════════════
def _compact_layer_kv(
    kv_pool:        KVCachePool,
    layer_idx:      int,
    keep_positions: list[int],
    seq_state:      SequenceState,
) -> None:
    """
    将 keep_positions 处的 KV 在单层中搬移到逻辑位置 0..len(keep_positions)-1。

    读取：gather（一次向量化操作）
    写回：按目标物理块分组 scatter_，kernel launch 数 = ceil(keep_count / block_size)
          比朴素 for 循环少 block_size 倍（默认 16x）。

    先完整读取再写回，不存在读写位置重叠问题。
    """
    block_table = seq_state.block_table
    block_size  = kv_pool.block_size
    keep_count  = len(keep_positions)
    device      = kv_pool.data.device

    if keep_count == 0:
        return

    # layer_cache: [num_blocks, 2, num_kv_heads, block_size, head_dim]
    layer_cache = kv_pool.data[layer_idx]

    # ── Step 1: 批量 gather 读取 ─────────────────────────────────────────────
    src_phys = torch.tensor(
        [block_table[p // block_size] for p in keep_positions],
        dtype=torch.long, device=device,
    )
    offs_t = torch.tensor(
        [p % block_size for p in keep_positions],
        dtype=torch.long, device=device,
    )

    # src_blocks: [keep_count, 2, num_kv_heads, block_size, head_dim]
    src_blocks    = layer_cache[src_phys]
    offs_expanded = offs_t.view(keep_count, 1, 1, 1, 1).expand(
        keep_count, 2, kv_pool.num_kv_heads, 1, kv_pool.head_dim
    )
    # gathered: [keep_count, 2, num_kv_heads, head_dim]（独立张量）
    gathered = src_blocks.gather(3, offs_expanded).squeeze(3)

    # ── Step 2: 按目标物理块分组 scatter_ 写回 ───────────────────────────────
    # 对新位置 0..keep_count-1 按目标物理块分组，每组对应一次 scatter_ kernel
    dest_groups: dict[int, tuple[list[int], list[int]]] = {}
    for new_pos in range(keep_count):
        dst_phys = block_table[new_pos // block_size]
        dst_off  = new_pos % block_size
        if dst_phys not in dest_groups:
            dest_groups[dst_phys] = ([], [])
        dest_groups[dst_phys][0].append(dst_off)   # slot offset
        dest_groups[dst_phys][1].append(new_pos)   # gathered 中的行号

    for dst_phys, (offs_list, row_list) in dest_groups.items():
        n        = len(offs_list)
        offs_blk = torch.tensor(offs_list, dtype=torch.long, device=device)

        # src_g: [n, 2, num_kv_heads, head_dim] → [2, num_kv_heads, n, head_dim]
        src_g = gathered[row_list].permute(1, 2, 0, 3)

        # index: [2, num_kv_heads, n, head_dim]，沿 block_size 维(dim=2)写
        index = offs_blk[None, None, :, None].expand(
            2, kv_pool.num_kv_heads, n, kv_pool.head_dim
        )

        # layer_cache[dst_phys]: [2, num_kv_heads, block_size, head_dim]（原地 view）
        layer_cache[dst_phys].scatter_(2, index, src_g)
