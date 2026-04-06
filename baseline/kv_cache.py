#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KV Cache 相关数据结构：
  BlockAllocator  —— 物理块空闲链表
  KVCachePool     —— 多层 KV 物理块存储
  SequenceState   —— 每条序列的 block_table + seq_len
"""

import math
import torch


# ══════════════════════════════════════════════════════════════════════════════
# BlockAllocator  ——  管理物理块的分配与释放
# ══════════════════════════════════════════════════════════════════════════════
class BlockAllocator:
    def __init__(self, num_blocks: int):
        self._free: list[int] = list(range(num_blocks))

    def allocate(self) -> int:
        if not self._free:
            raise RuntimeError("KV cache OOM：无可用物理块，请增大 --num_blocks")
        return self._free.pop()

    def free(self, block_ids: list[int]) -> None:
        self._free.extend(block_ids)

    @property
    def num_free(self) -> int:
        return len(self._free)


# ══════════════════════════════════════════════════════════════════════════════
# KVCachePool  ——  多层 KV 物理块存储
# ══════════════════════════════════════════════════════════════════════════════
class KVCachePool:
    """
    data layout: [num_layers, num_blocks, 2, num_kv_heads, block_size, head_dim]
                                          ↑K/V
    所有层共享同一套逻辑/物理块编号（block_table），但各层的 KV 数据独立存储。
    """

    def __init__(
        self,
        num_layers:   int,
        num_blocks:   int,
        num_kv_heads: int,
        head_dim:     int,
        block_size:   int,
        dtype,
        device,
    ):
        self.block_size   = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim     = head_dim
        self.data = torch.zeros(
            num_layers, num_blocks, 2, num_kv_heads, block_size, head_dim,
            dtype=dtype, device=device,
        )

    def write_tokens(
        self,
        layer_idx:   int,
        k: torch.Tensor,   # [seq_len, num_kv_heads, head_dim]
        v: torch.Tensor,   # [seq_len, num_kv_heads, head_dim]
        block_table: list[int],
        start_pos:   int,
    ) -> None:
        seq_len = k.shape[0]
        cursor = 0
        pos = start_pos
        while cursor < seq_len:
            blk_idx = pos // self.block_size
            blk_off = pos % self.block_size
            take = min(self.block_size - blk_off, seq_len - cursor)
            phys = block_table[blk_idx]

            chunk_k = k[cursor:cursor + take].transpose(0, 1).contiguous()
            chunk_v = v[cursor:cursor + take].transpose(0, 1).contiguous()
            self.data[layer_idx, phys, 0, :, blk_off:blk_off + take, :] = chunk_k
            self.data[layer_idx, phys, 1, :, blk_off:blk_off + take, :] = chunk_v

            cursor += take
            pos += take

    def write_decode_tokens(
        self,
        layer_idx: int,
        k: torch.Tensor,            # [batch, num_kv_heads, head_dim]
        v: torch.Tensor,            # [batch, num_kv_heads, head_dim]
        phys_blocks: torch.Tensor,  # [batch] int32 / int64
        slot_offsets: torch.Tensor, # [batch] int32 / int64
    ) -> None:
        """
        decode 阶段批量写入单 token 的 K/V，避免逐请求 Python 循环。
        """
        layer_view = self.data[layer_idx]
        phys_blocks = phys_blocks.to(dtype=torch.long)
        slot_offsets = slot_offsets.to(dtype=torch.long)
        layer_view[phys_blocks, 0, :, slot_offsets, :] = k
        layer_view[phys_blocks, 1, :, slot_offsets, :] = v

    def write_prefill_batch(
        self,
        layer_idx:       int,
        k: torch.Tensor,             # [prefill_bsz, num_kv_heads, q_len, head_dim]
        v: torch.Tensor,
        src_seq_idx: torch.Tensor,   # [total_tokens] int32
        src_tok_pos: torch.Tensor,   # [total_tokens] int32
        dst_phys: torch.Tensor,      # [total_tokens] int32
        dst_blk_off: torch.Tensor,   # [total_tokens] int32
    ) -> None:
        """
        mixed_mode 专用：将多条 prefill 序列的全部 token K/V 一次性
        scatter 写入 paged cache，无 Python 逐 token 循环。
        """
        from triton_kernel import prefill_kv_scatter
        prefill_kv_scatter(
            k, v, self.data[layer_idx],
            src_seq_idx, src_tok_pos, dst_phys, dst_blk_off,
        )

    def scatter_decode_kv(
        self,
        layer_idx:    int,
        k: torch.Tensor,           # [bsz, num_kv_heads, head_dim]
        v: torch.Tensor,           # [bsz, num_kv_heads, head_dim]
        phys_blocks: torch.Tensor, # [bsz] int32 — 各序列的物理块 ID
        blk_offsets: torch.Tensor, # [bsz] int32 — 各序列在块内的偏移
    ) -> None:
        """
        CUDA-graph 兼容的批量 decode KV 写入（Triton kernel）。
        全程使用 CUDA tensor 索引，不含 Python int/list。
        """
        from triton_kernel import decode_kv_scatter
        decode_kv_scatter(k, v, self.data[layer_idx], phys_blocks, blk_offsets)

    def layer_cache(self, layer_idx: int) -> torch.Tensor:
        """返回单层 KV cache 视图 [num_blocks, 2, num_kv_heads, block_size, head_dim]。"""
        return self.data[layer_idx]


# ══════════════════════════════════════════════════════════════════════════════
# SequenceState  ——  每条序列的块映射与长度
# ══════════════════════════════════════════════════════════════════════════════
class SequenceState:
    def __init__(self, allocator: BlockAllocator, block_size: int):
        self._allocator = allocator
        self.block_size = block_size
        self.block_table: list[int] = []
        self.seq_len:     int       = 0

    def ensure_blocks_for(self, total_tokens: int) -> None:
        needed = math.ceil(total_tokens / self.block_size)
        while len(self.block_table) < needed:
            self.block_table.append(self._allocator.allocate())

    def release(self) -> None:
        self._allocator.free(self.block_table)
        self.block_table = []
        self.seq_len     = 0
