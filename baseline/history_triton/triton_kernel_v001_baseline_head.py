#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Triton kernel 与封装函数：
  _paged_decode_kernel  —— decode 阶段 batch paged attention（Triton JIT）
  paged_attn_decode()   —— kernel 封装，支持 batch
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(
    # Q: [batch, num_heads, head_dim]
    Q_ptr,   stride_qb,  stride_qh,  stride_qd,
    # KV cache (单层): [num_blocks, 2, num_kv_heads, block_size, head_dim]
    KV_ptr,  stride_kb,  stride_k2,  stride_kh,  stride_ks,  stride_kd,
    # block_table: [batch, max_blocks_per_seq]
    BT_ptr,  stride_btb, stride_btn,
    # seq_lens: [batch]  每条序列实际长度（含当前新 token）
    SL_ptr,
    # output: [batch, num_heads, head_dim]
    Out_ptr, stride_ob,  stride_oh,  stride_od,
    # 运行时标量
    max_blocks_per_seq: int,   # block_table 列数（所有序列统一上界）
    # 编译期常量
    HEAD_DIM:   tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GQA_RATIO:  tl.constexpr,
    SCALE:      tl.constexpr,
):
    """
    grid = (batch_size, num_heads)
    每个 Triton block 处理一条序列的一个 query head。
    使用 Flash Attention 风格的 online softmax，逐 KV 块累加。
    """
    batch_idx = tl.program_id(0)
    head_idx  = tl.program_id(1)
    kv_head   = head_idx // GQA_RATIO

    offs_d = tl.arange(0, HEAD_DIM)

    # 加载当前 token 的 Q 向量 [HEAD_DIM]
    q = tl.load(
        Q_ptr + batch_idx * stride_qb + head_idx * stride_qh + offs_d * stride_qd
    ).to(tl.float32)

    seq_len = tl.load(SL_ptr + batch_idx)

    # Online softmax 状态
    m_i = tl.full([1], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    offs_s = tl.arange(0, BLOCK_SIZE)

    for blk_logical in tl.range(0, max_blocks_per_seq):
        phys = tl.load(BT_ptr + batch_idx * stride_btb + blk_logical * stride_btn)

        blk_start = blk_logical * BLOCK_SIZE
        # 超出本序列范围的块 valid=0，其 score 全为 -inf，不影响累加结果
        valid = tl.where(
            blk_start < seq_len,
            tl.minimum(BLOCK_SIZE, seq_len - blk_start),
            0,
        )
        mask = offs_s < valid

        # ── 加载 K block ──
        k_base = phys * stride_kb + 0 * stride_k2 + kv_head * stride_kh
        k = tl.load(
            KV_ptr + k_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask[:, None], other=0.0,
        ).to(tl.float32)

        scores = tl.sum(q[None, :] * k, axis=1) * SCALE
        scores = tl.where(mask, scores, float("-inf"))

        m_new      = tl.maximum(m_i, tl.max(scores, axis=0))
        exp_scores = tl.exp(scores - m_new)
        l_new      = tl.exp(m_i - m_new) * l_i + tl.sum(exp_scores, axis=0)

        # ── 加载 V block ──
        v_base = phys * stride_kb + 1 * stride_k2 + kv_head * stride_kh
        v = tl.load(
            KV_ptr + v_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask[:, None], other=0.0,
        ).to(tl.float32)

        acc = acc * (tl.exp(m_i - m_new) * l_i / l_new) \
            + tl.sum(exp_scores[:, None] * v, axis=0) / l_new

        m_i = m_new
        l_i = l_new

    tl.store(
        Out_ptr + batch_idx * stride_ob + head_idx * stride_oh + offs_d * stride_od,
        acc.to(tl.float16),
    )


def paged_attn_decode(
    q:           torch.Tensor,   # [batch, num_heads, head_dim]
    layer_cache: torch.Tensor,   # [num_blocks, 2, num_kv_heads, block_size, head_dim]
    block_table: torch.Tensor,   # [batch, max_blocks_per_seq]  int32, padded with 0
    seq_lens:    torch.Tensor,   # [batch]  int32，每条序列含新 token 的总长度
) -> torch.Tensor:               # [batch, num_heads, head_dim]
    batch        = q.shape[0]
    num_heads    = q.shape[1]
    head_dim     = q.shape[2]
    num_kv_heads = layer_cache.shape[2]
    block_size   = layer_cache.shape[3]
    max_blocks   = block_table.shape[1]

    assert (head_dim & (head_dim - 1)) == 0, "head_dim 须为 2 的幂次（Triton 限制）"

    scale = 1.0 / math.sqrt(head_dim)
    out   = torch.empty_like(q)

    _paged_decode_kernel[(batch, num_heads)](
        q,          q.stride(0),          q.stride(1),          q.stride(2),
        layer_cache,
        layer_cache.stride(0), layer_cache.stride(1),
        layer_cache.stride(2), layer_cache.stride(3), layer_cache.stride(4),
        block_table, block_table.stride(0), block_table.stride(1),
        seq_lens,
        out,         out.stride(0),        out.stride(1),        out.stride(2),
        max_blocks_per_seq = max_blocks,
        HEAD_DIM           = head_dim,
        BLOCK_SIZE         = block_size,
        GQA_RATIO          = num_heads // num_kv_heads,
        SCALE              = scale,
    )
    return out
