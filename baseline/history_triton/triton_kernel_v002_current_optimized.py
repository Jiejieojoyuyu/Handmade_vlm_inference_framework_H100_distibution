#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Triton kernel 与封装函数：
  _paged_decode_kernel_single     —— 改良版单阶段 decode kernel
  _paged_decode_kernel_partition  —— 长序列分区并行 kernel
  _paged_decode_kernel_reduce     —— 分区 softmax 归并 kernel
  paged_attn_decode()             —— 自动选择执行路径
"""

import math

import torch
import triton
import triton.language as tl


_PARTITION_BLOCK_CHOICES = (8, 16, 32, 64, 128)
_WORKSPACE_CACHE: dict[tuple[int, int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=["HEAD_DIM", "BLOCK_SIZE", "GQA_RATIO"],
)
@triton.jit
def _paged_decode_kernel_single(
    # Q: [batch, num_heads, head_dim]
    Q_ptr, stride_qb, stride_qh, stride_qd,
    # KV cache (单层): [num_blocks, 2, num_kv_heads, block_size, head_dim]
    KV_ptr, stride_kb, stride_k2, stride_kh, stride_ks, stride_kd,
    # block_table: [batch, max_blocks_per_seq]
    BT_ptr, stride_btb, stride_btn,
    # seq_lens: [batch]
    SL_ptr,
    # output: [batch, num_heads, head_dim]
    Out_ptr, stride_ob, stride_oh, stride_od,
    # 运行时标量
    scale,
    # 编译期常量
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GQA_RATIO: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    kv_head = head_idx // GQA_RATIO

    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, BLOCK_SIZE)

    q = tl.load(
        Q_ptr + batch_idx * stride_qb + head_idx * stride_qh + offs_d * stride_qd
    )
    q_f32 = q.to(tl.float32)

    seq_len = tl.load(SL_ptr + batch_idx)
    seq_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    m_i = tl.max(tl.full([1], float("-inf"), dtype=tl.float32), axis=0)
    l_i = tl.sum(tl.zeros([1], dtype=tl.float32), axis=0)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for blk_logical in tl.range(0, seq_blocks):
        phys = tl.load(BT_ptr + batch_idx * stride_btb + blk_logical * stride_btn)

        blk_start = blk_logical * BLOCK_SIZE
        valid = tl.minimum(BLOCK_SIZE, seq_len - blk_start)
        mask_s = offs_s < valid

        k_base = phys * stride_kb + kv_head * stride_kh
        k = tl.load(
            KV_ptr + k_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask_s[:, None],
            other=0.0,
        )
        scores = tl.sum(q_f32[None, :] * k.to(tl.float32), axis=1) * scale
        scores = tl.where(mask_s, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new)

        v_base = phys * stride_kb + stride_k2 + kv_head * stride_kh
        v = tl.load(
            KV_ptr + v_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask_s[:, None],
            other=0.0,
        )

        acc = acc * alpha + tl.sum(exp_scores[:, None] * v.to(tl.float32), axis=0)
        l_i = l_i * alpha + tl.sum(exp_scores, axis=0)
        m_i = m_new

    out = tl.where(l_i > 0, acc / l_i, 0.0)
    tl.store(
        Out_ptr + batch_idx * stride_ob + head_idx * stride_oh + offs_d * stride_od,
        out,
    )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=8, num_stages=4),
    ],
    key=["HEAD_DIM", "BLOCK_SIZE", "GQA_RATIO", "PARTITION_BLOCKS"],
)
@triton.jit
def _paged_decode_kernel_partition(
    # Q: [batch, num_heads, head_dim]
    Q_ptr, stride_qb, stride_qh, stride_qd,
    # KV cache (单层): [num_blocks, 2, num_kv_heads, block_size, head_dim]
    KV_ptr, stride_kb, stride_k2, stride_kh, stride_ks, stride_kd,
    # block_table: [batch, max_blocks_per_seq]
    BT_ptr, stride_btb, stride_btn,
    # seq_lens: [batch]
    SL_ptr,
    # partial max / sum / acc
    PM_ptr, stride_pmb, stride_pmh, stride_pmp,
    PL_ptr, stride_plb, stride_plh, stride_plp,
    PA_ptr, stride_pab, stride_pah, stride_pap, stride_pad,
    # 运行时标量
    scale,
    # 编译期常量
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    GQA_RATIO: tl.constexpr,
    PARTITION_BLOCKS: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    part_idx = tl.program_id(2)
    kv_head = head_idx // GQA_RATIO

    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, BLOCK_SIZE)

    q = tl.load(
        Q_ptr + batch_idx * stride_qb + head_idx * stride_qh + offs_d * stride_qd
    )
    q_f32 = q.to(tl.float32)

    seq_len = tl.load(SL_ptr + batch_idx)
    seq_blocks = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    blk_begin = part_idx * PARTITION_BLOCKS
    blk_end = tl.minimum(blk_begin + PARTITION_BLOCKS, seq_blocks)

    pm_ptr = PM_ptr + batch_idx * stride_pmb + head_idx * stride_pmh + part_idx * stride_pmp
    pl_ptr = PL_ptr + batch_idx * stride_plb + head_idx * stride_plh + part_idx * stride_plp
    pa_ptr = PA_ptr + batch_idx * stride_pab + head_idx * stride_pah + part_idx * stride_pap + offs_d * stride_pad

    if blk_begin >= seq_blocks:
        tl.store(pm_ptr, float("-inf"))
        tl.store(pl_ptr, 0.0)
        tl.store(pa_ptr, 0.0)
        return

    m_i = tl.max(tl.full([1], float("-inf"), dtype=tl.float32), axis=0)
    l_i = tl.sum(tl.zeros([1], dtype=tl.float32), axis=0)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for blk_logical in tl.range(blk_begin, blk_end):
        phys = tl.load(BT_ptr + batch_idx * stride_btb + blk_logical * stride_btn)

        blk_start = blk_logical * BLOCK_SIZE
        valid = tl.minimum(BLOCK_SIZE, seq_len - blk_start)
        mask_s = offs_s < valid

        k_base = phys * stride_kb + kv_head * stride_kh
        k = tl.load(
            KV_ptr + k_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask_s[:, None],
            other=0.0,
        )
        scores = tl.sum(q_f32[None, :] * k.to(tl.float32), axis=1) * scale
        scores = tl.where(mask_s, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new)

        v_base = phys * stride_kb + stride_k2 + kv_head * stride_kh
        v = tl.load(
            KV_ptr + v_base + offs_s[:, None] * stride_ks + offs_d[None, :] * stride_kd,
            mask=mask_s[:, None],
            other=0.0,
        )

        acc = acc * alpha + tl.sum(exp_scores[:, None] * v.to(tl.float32), axis=0)
        l_i = l_i * alpha + tl.sum(exp_scores, axis=0)
        m_i = m_new

    tl.store(pm_ptr, m_i)
    tl.store(pl_ptr, l_i)
    tl.store(pa_ptr, acc)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=4),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["HEAD_DIM"],
)
@triton.jit
def _paged_decode_kernel_reduce(
    PM_ptr, stride_pmb, stride_pmh, stride_pmp,
    PL_ptr, stride_plb, stride_plh, stride_plp,
    PA_ptr, stride_pab, stride_pah, stride_pap, stride_pad,
    Out_ptr, stride_ob, stride_oh, stride_od,
    num_partitions,
    HEAD_DIM: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    offs_d = tl.arange(0, HEAD_DIM)

    m_i = tl.max(tl.full([1], float("-inf"), dtype=tl.float32), axis=0)
    l_i = tl.sum(tl.zeros([1], dtype=tl.float32), axis=0)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for part_idx in tl.range(0, num_partitions):
        m_p = tl.load(PM_ptr + batch_idx * stride_pmb + head_idx * stride_pmh + part_idx * stride_pmp)
        l_p = tl.load(PL_ptr + batch_idx * stride_plb + head_idx * stride_plh + part_idx * stride_plp)
        acc_p = tl.load(
            PA_ptr + batch_idx * stride_pab + head_idx * stride_pah + part_idx * stride_pap + offs_d * stride_pad
        )

        m_new = tl.maximum(m_i, m_p)
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(m_p - m_new)

        acc = acc * alpha + acc_p * beta
        l_i = l_i * alpha + l_p * beta
        m_i = m_new

    out = tl.where(l_i > 0, acc / l_i, 0.0)
    tl.store(
        Out_ptr + batch_idx * stride_ob + head_idx * stride_oh + offs_d * stride_od,
        out,
    )


def _workspace_key(
    q: torch.Tensor,
    batch: int,
    num_heads: int,
    num_partitions: int,
    head_dim: int,
) -> tuple[int, int, int, int, int]:
    return (q.device.index, batch, num_heads, num_partitions, head_dim)


def _get_workspace(
    q: torch.Tensor,
    batch: int,
    num_heads: int,
    num_partitions: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = _workspace_key(q, batch, num_heads, num_partitions, head_dim)
    workspace = _WORKSPACE_CACHE.get(key)
    if workspace is None:
        partial_m = torch.empty((batch, num_heads, num_partitions), device=q.device, dtype=torch.float32)
        partial_l = torch.empty((batch, num_heads, num_partitions), device=q.device, dtype=torch.float32)
        partial_acc = torch.empty(
            (batch, num_heads, num_partitions, head_dim),
            device=q.device,
            dtype=torch.float32,
        )
        workspace = (partial_m, partial_l, partial_acc)
        _WORKSPACE_CACHE[key] = workspace
    return workspace


def _choose_partition_blocks(
    batch: int,
    num_heads: int,
    max_blocks: int,
    device: torch.device,
) -> int | None:
    if max_blocks <= 1:
        return None

    props = torch.cuda.get_device_properties(device)
    target_programs = props.multi_processor_count * (2 if props.major >= 9 else 1)
    base_programs = max(batch * num_heads, 1)
    target_partitions = math.ceil(target_programs / base_programs)

    min_blocks_for_split = 16 if props.major >= 9 else 32
    if max_blocks < min_blocks_for_split:
        return None

    target_partitions = max(target_partitions, 2 if props.major >= 9 else 1)
    target_partitions = min(target_partitions, 32 if props.major >= 9 else 8, max_blocks)
    if target_partitions <= 1:
        return None

    blocks_per_partition = math.ceil(max_blocks / target_partitions)
    for candidate in _PARTITION_BLOCK_CHOICES:
        if blocks_per_partition <= candidate:
            partition_blocks = candidate
            break
    else:
        partition_blocks = _PARTITION_BLOCK_CHOICES[-1]

    num_partitions = math.ceil(max_blocks / partition_blocks)
    return partition_blocks if num_partitions > 1 else None


def paged_attn_decode(
    q: torch.Tensor,           # [batch, num_heads, head_dim]
    layer_cache: torch.Tensor,  # [num_blocks, 2, num_kv_heads, block_size, head_dim]
    block_table: torch.Tensor,  # [batch, max_blocks_per_seq] int32
    seq_lens: torch.Tensor,     # [batch] int32，每条序列含新 token 的总长度
) -> torch.Tensor:              # [batch, num_heads, head_dim]
    batch = q.shape[0]
    num_heads = q.shape[1]
    head_dim = q.shape[2]
    num_kv_heads = layer_cache.shape[2]
    block_size = layer_cache.shape[3]
    max_blocks = block_table.shape[1]

    assert q.is_cuda and layer_cache.is_cuda, "paged_attn_decode 仅支持 CUDA tensor"
    assert (head_dim & (head_dim - 1)) == 0, "head_dim 须为 2 的幂次（Triton 限制）"
    assert num_heads % num_kv_heads == 0, "num_heads 必须能整除 num_kv_heads（GQA）"

    q = q.contiguous()
    block_table = block_table.contiguous()
    seq_lens = seq_lens.contiguous()
    scale = 1.0 / math.sqrt(head_dim)
    gqa_ratio = num_heads // num_kv_heads
    out = torch.empty_like(q)

    partition_blocks = _choose_partition_blocks(batch, num_heads, max_blocks, q.device)
    if partition_blocks is not None:
        num_partitions = math.ceil(max_blocks / partition_blocks)
        partial_m, partial_l, partial_acc = _get_workspace(
            q, batch, num_heads, num_partitions, head_dim
        )

        _paged_decode_kernel_partition[(batch, num_heads, num_partitions)](
            q, q.stride(0), q.stride(1), q.stride(2),
            layer_cache,
            layer_cache.stride(0), layer_cache.stride(1),
            layer_cache.stride(2), layer_cache.stride(3), layer_cache.stride(4),
            block_table, block_table.stride(0), block_table.stride(1),
            seq_lens,
            partial_m, partial_m.stride(0), partial_m.stride(1), partial_m.stride(2),
            partial_l, partial_l.stride(0), partial_l.stride(1), partial_l.stride(2),
            partial_acc,
            partial_acc.stride(0), partial_acc.stride(1),
            partial_acc.stride(2), partial_acc.stride(3),
            scale,
            HEAD_DIM=head_dim,
            BLOCK_SIZE=block_size,
            GQA_RATIO=gqa_ratio,
            PARTITION_BLOCKS=partition_blocks,
        )
        _paged_decode_kernel_reduce[(batch, num_heads)](
            partial_m, partial_m.stride(0), partial_m.stride(1), partial_m.stride(2),
            partial_l, partial_l.stride(0), partial_l.stride(1), partial_l.stride(2),
            partial_acc,
            partial_acc.stride(0), partial_acc.stride(1),
            partial_acc.stride(2), partial_acc.stride(3),
            out, out.stride(0), out.stride(1), out.stride(2),
            num_partitions,
            HEAD_DIM=head_dim,
        )
        return out

    _paged_decode_kernel_single[(batch, num_heads)](
        q, q.stride(0), q.stride(1), q.stride(2),
        layer_cache,
        layer_cache.stride(0), layer_cache.stride(1),
        layer_cache.stride(2), layer_cache.stride(3), layer_cache.stride(4),
        block_table, block_table.stride(0), block_table.stride(1),
        seq_lens,
        out, out.stride(0), out.stride(1), out.stride(2),
        scale,
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        GQA_RATIO=gqa_ratio,
    )
    return out
