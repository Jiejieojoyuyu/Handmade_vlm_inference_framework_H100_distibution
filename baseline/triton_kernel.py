#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Triton kernel 与封装函数：
  _paged_decode_kernel_single     —— 改良版单阶段 decode kernel
  _paged_decode_kernel_partition  —— 长序列分区并行 kernel
  _paged_decode_kernel_reduce     —— 分区 softmax 归并 kernel
  paged_attn_decode()             —— 自动选择执行路径
  _wna16_gemv_kernel / wna16_gemv()          —— GPTQ/AWQ int4/int8 decode GEMV
  _wna16_dequant_kernel / dequantize_wna16() —— prefill 反量化辅助
  _flash_attn_prefill_kernel / flash_attn_prefill() —— prefill Flash Attention
  _swiglu_fused_gemv_kernel / swiglu_fused_gemv()   —— decode Fused SwiGLU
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


# ══════════════════════════════════════════════════════════════════════════════
# WNA16 GEMV kernel（decode 阶段：intN 权重 × fp16 激活，N = 4 或 8）
# ══════════════════════════════════════════════════════════════════════════════

# 每个 Triton program 处理的输出列数
_WNA16_BLOCK_N = 64


@triton.jit
def _wna16_gemv_kernel(
    # X: [B, K] fp16
    X_ptr,   stride_xb, stride_xk,
    # qweight: [K//PACK, N] int32  (PACK = 32//BITS，每 int32 沿 K 方向存 PACK 个 intN)
    W_ptr,   stride_wk, stride_wn,
    # scales:  [G, N] fp16,  G = K // group_size
    S_ptr,   stride_sg, stride_sn,
    # qzeros:  [G, N//PACK] int32（非对称时有效；对称时传空 tensor，不加载）
    Z_ptr,   stride_zg, stride_zn,
    # output:  [B, N] fp16
    O_ptr,   stride_ob, stride_on,
    K, N, G,
    SYM:        tl.constexpr,   # True = 对称量化
    BITS:       tl.constexpr,   # 量化位宽：4 或 8
    PACK:       tl.constexpr,   # = 32 // BITS，每 int32 打包的元素数
    MASK:       tl.constexpr,   # = (1 << BITS) - 1
    GROUP_SIZE: tl.constexpr,   # 量化 group 大小，如 128
    BLOCK_N:    tl.constexpr,   # 输出列 tile 大小，如 64
):
    """
    grid = (B, cdiv(N, BLOCK_N))
    每个 program 负责一条序列 × BLOCK_N 列输出的累加。

    核心公式（非对称）：
        out[b,n] = Σ_g scale[g,n] * (raw_dot[g,n] − zero[g,n] * x_sum[g])
    其中 raw_dot 是整型权重与 x 的内积，避免展开 fp [GROUP_SIZE, N] 矩阵。
    """

    b_idx  = tl.program_id(0)
    n_tile = tl.program_id(1)

    n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for g in tl.range(0, G):
        k0 = g * GROUP_SIZE

        # ── scale [BLOCK_N] fp32 ──────────────────────────────────────────
        s = tl.load(
            S_ptr + g * stride_sg + n_offs * stride_sn,
            mask=n_mask, other=1.0,
        ).to(tl.float32)

        # ── zero point [BLOCK_N] fp32 ─────────────────────────────────────
        # qzeros[g, n//PACK] 以 int32 打包 PACK 个 intN zero；
        # 每个 zero 实际值 = 存储值 + 1（auto-gptq 约定）。
        if SYM:
            zero = tl.zeros([BLOCK_N], dtype=tl.float32)
        else:
            z_packed = tl.load(
                Z_ptr + g * stride_zg + (n_offs // PACK) * stride_zn,
                mask=n_mask, other=0,
            )
            zero = ((z_packed >> ((n_offs % PACK) * BITS)) & MASK).to(tl.float32) + 1.0

        # ── packed weight tile [GROUP_SIZE//PACK, BLOCK_N] int32 ──────────
        kp_offs = k0 // PACK + tl.arange(0, GROUP_SIZE // PACK)
        w_tile  = tl.load(
            W_ptr + kp_offs[:, None] * stride_wk + n_offs[None, :] * stride_wn,
            mask=(kp_offs[:, None] < K // PACK) & n_mask[None, :],
            other=0,
        )  # [GROUP_SIZE//PACK, BLOCK_N] int32

        # ── 逐槽展开 + 点积 ───────────────────────────────────────────────
        # auto-gptq 格式：权重以无符号存储，zero_point 由 qzeros 给出。
        # SYM=True（无 qzeros）：zero=0，即 w_fp = w_uint * scale。
        raw_dot = tl.zeros([BLOCK_N], dtype=tl.float32)
        x_sum   = tl.zeros([1],       dtype=tl.float32)

        for slot in tl.static_range(PACK):
            x_k = k0 + tl.arange(0, GROUP_SIZE // PACK) * PACK + slot
            x_s = tl.load(
                X_ptr + b_idx * stride_xb + x_k * stride_xk,
                mask=x_k < K, other=0.0,
            ).to(tl.float32)                                     # [GROUP_SIZE//PACK]

            w_bits = ((w_tile >> (slot * BITS)) & MASK).to(tl.float32)

            raw_dot += tl.sum(x_s[:, None] * w_bits, axis=0)
            x_sum   += tl.sum(x_s)

        # w_fp = (w_uint - zero) * scale；SYM=True 时 zero=0
        acc += s * (raw_dot - zero * x_sum)

    tl.store(
        O_ptr + b_idx * stride_ob + n_offs * stride_on,
        acc.to(tl.float16),
        mask=n_mask,
    )


def wna16_gemv(
    x:          torch.Tensor,        # [B, K] fp16
    qweight:    torch.Tensor,        # [K//PACK, N] int32
    scales:     torch.Tensor,        # [G, N] fp16
    qzeros:     torch.Tensor | None, # [G, N//PACK] int32；对称量化时为 None
    group_size: int,
    sym:        bool,
    bits:       int,                 # 4 或 8
) -> torch.Tensor:                   # [B, N] fp16
    """WNA16 GEMV：decode 阶段调用，返回 [B, N] fp16。支持 bits=4 和 bits=8。"""
    B, K = x.shape
    N    = qweight.shape[1]
    G    = scales.shape[0]
    out  = torch.empty(B, N, dtype=torch.float16, device=x.device)

    _sym    = qzeros is None
    _qzeros = qzeros if (qzeros is not None) else torch.empty(
        (0, 0), dtype=torch.int32, device=x.device)

    _pack = 32 // bits
    _mask = (1 << bits) - 1
    grid  = (B, triton.cdiv(N, _WNA16_BLOCK_N))
    _wna16_gemv_kernel[grid](
        x,        x.stride(0),        x.stride(1),
        qweight,  qweight.stride(0),  qweight.stride(1),
        scales,   scales.stride(0),   scales.stride(1),
        _qzeros,  _qzeros.stride(0) if _qzeros.numel() > 0 else 1,
                  _qzeros.stride(1) if _qzeros.numel() > 0 else 1,
        out,      out.stride(0),      out.stride(1),
        K=K, N=N, G=G,
        SYM=_sym,
        BITS=bits,
        PACK=_pack,
        MASK=_mask,
        GROUP_SIZE=group_size,
        BLOCK_N=_WNA16_BLOCK_N,
    )
    return out


# 向后兼容别名
def w4a16_gemv(x, qweight, scales, qzeros, group_size, sym):
    return wna16_gemv(x, qweight, scales, qzeros, group_size, sym, bits=4)


# ══════════════════════════════════════════════════════════════════════════════
# WNA16 dequant kernel（prefill 前置：intN → fp16，然后走标准 torch.mm）
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _wna16_dequant_kernel(
    W_ptr,  stride_wk, stride_wn,
    S_ptr,  stride_sg, stride_sn,
    Z_ptr,  stride_zg, stride_zn,
    O_ptr,  stride_ok, stride_on,
    K, N,
    SYM:        tl.constexpr,
    BITS:       tl.constexpr,
    PACK:       tl.constexpr,   # = 32 // BITS
    MASK:       tl.constexpr,   # = (1 << BITS) - 1
    GROUP_SIZE: tl.constexpr,
    BLOCK_N:    tl.constexpr,
):
    """
    将 GPTQ intN 权重 [K//PACK, N] 反量化为 fp16 [K, N]。
    grid = (K // GROUP_SIZE, cdiv(N, BLOCK_N))
    每个 program 处理一个 group × BLOCK_N 列。
    """

    g_idx  = tl.program_id(0)
    n_tile = tl.program_id(1)

    k0     = g_idx * GROUP_SIZE
    n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    s = tl.load(
        S_ptr + g_idx * stride_sg + n_offs * stride_sn,
        mask=n_mask, other=1.0,
    ).to(tl.float32)

    if SYM:
        zero = tl.zeros([BLOCK_N], dtype=tl.float32)
    else:
        z_packed = tl.load(
            Z_ptr + g_idx * stride_zg + (n_offs // PACK) * stride_zn,
            mask=n_mask, other=0,
        )
        zero = ((z_packed >> ((n_offs % PACK) * BITS)) & MASK).to(tl.float32) + 1.0

    kp_offs = k0 // PACK + tl.arange(0, GROUP_SIZE // PACK)
    w_tile  = tl.load(
        W_ptr + kp_offs[:, None] * stride_wk + n_offs[None, :] * stride_wn,
        mask=(kp_offs[:, None] < K // PACK) & n_mask[None, :],
        other=0,
    )  # [GROUP_SIZE//PACK, BLOCK_N]

    for slot in tl.static_range(PACK):
        w_uint = (w_tile >> (slot * BITS)) & MASK               # int32, unsigned
        # w_fp = (w_uint - zero) * scale；SYM=True 时 zero=0
        w_fp = (w_uint.to(tl.float32) - zero[None, :]) * s[None, :]
        k_rows = k0 + tl.arange(0, GROUP_SIZE // PACK) * PACK + slot
        tl.store(
            O_ptr + k_rows[:, None] * stride_ok + n_offs[None, :] * stride_on,
            w_fp.to(tl.float16),
            mask=(k_rows[:, None] < K) & n_mask[None, :],
        )


def dequantize_wna16(
    qweight:    torch.Tensor,        # [K//PACK, N] int32
    scales:     torch.Tensor,        # [G, N] fp16
    qzeros:     torch.Tensor | None, # [G, N//PACK] int32
    group_size: int,
    sym:        bool,
    bits:       int,                 # 4 或 8
) -> torch.Tensor:                   # [K, N] fp16
    """将 GPTQ intN 权重反量化为 [K, N] fp16，供 prefill 的 torch.mm 使用。"""
    pack = 32 // bits
    K    = qweight.shape[0] * pack
    N    = qweight.shape[1]
    G    = K // group_size
    out  = torch.empty(K, N, dtype=torch.float16, device=qweight.device)

    _sym    = qzeros is None
    _qzeros = qzeros if (qzeros is not None) else torch.empty(
        (0, 0), dtype=torch.int32, device=qweight.device)

    _pack   = 32 // bits
    _mask   = (1 << bits) - 1
    BLOCK_N = 64
    grid    = (G, triton.cdiv(N, BLOCK_N))
    _wna16_dequant_kernel[grid](
        qweight, qweight.stride(0), qweight.stride(1),
        scales,  scales.stride(0),  scales.stride(1),
        _qzeros, _qzeros.stride(0) if _qzeros.numel() > 0 else 1,
                 _qzeros.stride(1) if _qzeros.numel() > 0 else 1,
        out,     out.stride(0),     out.stride(1),
        K=K, N=N,
        SYM=_sym,
        BITS=bits,
        PACK=_pack,
        MASK=_mask,
        GROUP_SIZE=group_size,
        BLOCK_N=BLOCK_N,
    )
    return out


# 向后兼容别名
def dequantize_w4a16(qweight, scales, qzeros, group_size, sym):
    return dequantize_wna16(qweight, scales, qzeros, group_size, sym, bits=4)


# ══════════════════════════════════════════════════════════════════════════════
# Flash Attention prefill kernel
# ══════════════════════════════════════════════════════════════════════════════
#
# 与 F.scaled_dot_product_attention 相比：
#   1. 不实例化完整 [B, H, q_len, q_len] attention matrix → O(q_len) SRAM
#   2. GQA 在 kernel 内处理（kv_h = h_idx // GQA_RATIO），无需 repeat_interleave 展开
#   3. 左 padding 通过 actual_lens 动态 mask，不依赖外部 attention_mask 张量
#   4. Causal：K loop 最多跑到 q_start + BLOCK_Q，之后的 tile 全部跳过
# ══════════════════════════════════════════════════════════════════════════════

_FA_BLOCK_Q = 64
_FA_BLOCK_K = 64


@triton.jit
def _flash_attn_prefill_kernel(
    # Q: [B, num_heads, q_len, HEAD_DIM]
    Q_ptr, stride_qb, stride_qh, stride_qs, stride_qd,
    # K: [B, num_kv_heads, q_len, HEAD_DIM]
    K_ptr, stride_kb, stride_kh, stride_ks, stride_kd,
    # V: [B, num_kv_heads, q_len, HEAD_DIM]
    V_ptr, stride_vb, stride_vh, stride_vs, stride_vd,
    # actual_lens: [B] int32，每条序列的有效 token 数（不含左 padding）
    AL_ptr,
    # Out: [B, num_heads, q_len, HEAD_DIM]
    O_ptr, stride_ob, stride_oh, stride_os, stride_od,
    q_len,      # padded 序列长度（运行时标量）
    num_heads,  # Q head 总数（运行时标量，用于拆分 bh_idx）
    scale,      # 1/sqrt(HEAD_DIM)
    HEAD_DIM:  tl.constexpr,
    GQA_RATIO: tl.constexpr,
    BLOCK_Q:   tl.constexpr,
    BLOCK_K:   tl.constexpr,
):
    """
    grid = (B * num_heads, cdiv(q_len, BLOCK_Q))
    每个 program 负责一条序列、一个 Q head、一个 Q tile 的完整 attention 计算。

    Online softmax（unnormalized accumulator）避免写回完整 attention matrix：
        acc   ← Σ_j  exp(s_ij − m_i) * v_j   （不除以 l，各 tile 累加时用 alpha 修正）
        l     ← Σ_j  exp(s_ij − m_i)
    最后 out = acc / l，全程 SRAM 内完成。
    """
    bh_idx = tl.program_id(0)
    q_tile = tl.program_id(1)

    b_idx = bh_idx // num_heads
    h_idx = bh_idx  % num_heads
    kv_h  = h_idx  // GQA_RATIO   # GQA：多个 Q head 对应同一 KV head

    actual_len = tl.load(AL_ptr + b_idx)
    pad_start  = q_len - actual_len   # 左 padding：有效 token 从此位置开始

    q_start = q_tile * BLOCK_Q
    q_offs  = q_start + tl.arange(0, BLOCK_Q)   # [BLOCK_Q]
    d_offs  = tl.arange(0, HEAD_DIM)             # [HEAD_DIM]

    # 加载 Q tile [BLOCK_Q, HEAD_DIM]
    q_mask  = q_offs < q_len
    q_blk   = tl.load(
        Q_ptr + b_idx * stride_qb + h_idx * stride_qh
              + q_offs[:, None] * stride_qs + d_offs[None, :] * stride_qd,
        mask=q_mask[:, None], other=0.0,
    ).to(tl.float32)

    # Online softmax 状态（unnormalized）
    m   = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
    l   = tl.zeros([BLOCK_Q],               dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, HEAD_DIM],     dtype=tl.float32)

    # Causal：k_start >= q_start + BLOCK_Q 的 tile 全被 mask，直接跳过
    k_limit = tl.minimum(q_start + BLOCK_Q, q_len)

    for k_start in tl.range(0, k_limit, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)   # [BLOCK_K]
        k_mask = k_offs < q_len

        # 加载 K tile [BLOCK_K, HEAD_DIM]
        k_blk = tl.load(
            K_ptr + b_idx * stride_kb + kv_h * stride_kh
                  + k_offs[:, None] * stride_ks + d_offs[None, :] * stride_kd,
            mask=k_mask[:, None], other=0.0,
        ).to(tl.float32)

        # 加载 V tile [BLOCK_K, HEAD_DIM]
        v_blk = tl.load(
            V_ptr + b_idx * stride_vb + kv_h * stride_vh
                  + k_offs[:, None] * stride_vs + d_offs[None, :] * stride_vd,
            mask=k_mask[:, None], other=0.0,
        ).to(tl.float32)

        # Scores [BLOCK_Q, BLOCK_K] = Q @ K^T * scale（fp16 → tensor core）
        scores = tl.dot(
            q_blk.to(tl.float16), tl.trans(k_blk.to(tl.float16))
        ).to(tl.float32) * scale

        # Causal mask：q 位置必须 >= k 位置
        causal_ok = q_offs[:, None] >= k_offs[None, :]
        # 左 padding mask：q 和 k 均需在有效区域内
        valid_q = q_offs[:, None] >= pad_start
        valid_k = k_offs[None, :] >= pad_start
        scores  = tl.where(causal_ok & valid_q & valid_k, scores, float("-inf"))

        # Online softmax 更新
        m_new = tl.maximum(m, tl.max(scores, axis=1))     # [BLOCK_Q]
        exp_s = tl.exp(scores - m_new[:, None])            # [BLOCK_Q, BLOCK_K]
        alpha = tl.exp(m - m_new)                          # [BLOCK_Q]

        l   = l * alpha + tl.sum(exp_s, axis=1)
        acc = acc * alpha[:, None] + tl.dot(
            exp_s.to(tl.float16), v_blk.to(tl.float16)
        ).to(tl.float32)
        m   = m_new

    # 归一化（l=0 意味着该行全是 padding，安全除以 1 输出 0）
    l_safe = tl.where(l > 0.0, l, 1.0)
    out    = acc / l_safe[:, None]

    # 只写回有效 Q 位置，padding 行跳过
    valid_out = (q_offs >= pad_start) & (q_offs < q_len)
    tl.store(
        O_ptr + b_idx * stride_ob + h_idx * stride_oh
              + q_offs[:, None] * stride_os + d_offs[None, :] * stride_od,
        out.to(tl.float16),
        mask=valid_out[:, None],
    )


def flash_attn_prefill(
    q:           torch.Tensor,   # [B, num_heads,    q_len, head_dim] fp16
    k:           torch.Tensor,   # [B, num_kv_heads, q_len, head_dim] fp16
    v:           torch.Tensor,   # [B, num_kv_heads, q_len, head_dim] fp16
    actual_lens: torch.Tensor,   # [B] int32，有效 token 数（不含左 padding）
) -> torch.Tensor:               # [B, num_heads, q_len, head_dim] fp16
    """
    Triton Flash Attention prefill。
    支持 GQA（num_heads != num_kv_heads）和左 padding（actual_lens[b] < q_len）。
    head_dim 须为 32 / 64 / 128（2 的幂次且 ≤ 128）。
    """
    B, num_heads, q_len, head_dim = q.shape
    num_kv_heads = k.shape[1]
    gqa_ratio    = num_heads // num_kv_heads
    scale        = 1.0 / math.sqrt(head_dim)

    assert head_dim in (32, 64, 128), \
        f"flash_attn_prefill 要求 head_dim ∈ {{32,64,128}}，当前 head_dim={head_dim}"
    assert num_heads % num_kv_heads == 0, "num_heads 必须整除 num_kv_heads"

    out  = torch.zeros(B, num_heads, q_len, head_dim,
                       dtype=torch.float16, device=q.device)

    grid = (B * num_heads, triton.cdiv(q_len, _FA_BLOCK_Q))
    _flash_attn_prefill_kernel[grid](
        q,   q.stride(0),   q.stride(1),   q.stride(2),   q.stride(3),
        k,   k.stride(0),   k.stride(1),   k.stride(2),   k.stride(3),
        v,   v.stride(0),   v.stride(1),   v.stride(2),   v.stride(3),
        actual_lens,
        out, out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        q_len=q_len,
        num_heads=num_heads,
        scale=scale,
        HEAD_DIM=head_dim,
        GQA_RATIO=gqa_ratio,
        BLOCK_Q=_FA_BLOCK_Q,
        BLOCK_K=_FA_BLOCK_K,
    )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Fused SwiGLU GEMV kernel（decode 阶段）
# ══════════════════════════════════════════════════════════════════════════════
#
# 传统流程（3 次独立 kernel）：
#   gate = gate_proj(x)        # GEMV，读权重 W_gate
#   up   = up_proj(x)          # GEMV，读权重 W_up
#   mid  = silu(gate) * up     # elementwise，写/读中间张量
#
# 融合后（1 次 kernel）：
#   - 一次遍历 K 维，同时累积 gate 和 up 的点积
#   - silu(gate) * up 全在寄存器内完成，中间结果不写回 HBM
#   - 输入 x 只读一次（节省 1 次 HBM 读取）
#   - 减少 2 次 kernel launch 开销
# ══════════════════════════════════════════════════════════════════════════════

_SWIGLU_BLOCK_K = 128
_SWIGLU_BLOCK_N = 64


@triton.jit
def _swiglu_fused_gemv_kernel(
    # X: [B, K] fp16
    X_ptr,  stride_xb,  stride_xk,
    # gate_weight: [N, K] fp16  (Linear.weight 行主序)
    Wg_ptr, stride_wgn, stride_wgk,
    # up_weight:   [N, K] fp16
    Wu_ptr, stride_wun, stride_wuk,
    # gate_bias / up_bias: [N] fp16（无 bias 时传虚拟空 tensor，不加载）
    Bg_ptr,
    Bu_ptr,
    # output: [B, N] fp16
    O_ptr,  stride_ob,  stride_on,
    K, N,
    HAS_BIAS: tl.constexpr,
    BLOCK_K:  tl.constexpr,
    BLOCK_N:  tl.constexpr,
):
    """
    grid = (B, cdiv(N, BLOCK_N))
    每个 program 负责一条序列 × BLOCK_N 列输出。

    核心优化：对同一个 x 片段，同时完成 gate 和 up 两个方向的点积累加，
    x 只读一次；silu(gate) * up 在寄存器内完成，无中间张量写回 HBM。
    """
    b_idx  = tl.program_id(0)
    n_tile = tl.program_id(1)

    n_offs = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    gate_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    up_acc   = tl.zeros([BLOCK_N], dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        # 加载输入 x 片段 [BLOCK_K]，gate 和 up 共用一次读取
        x = tl.load(
            X_ptr + b_idx * stride_xb + k_offs * stride_xk,
            mask=k_mask, other=0.0,
        ).to(tl.float32)

        # gate 权重 tile [BLOCK_N, BLOCK_K]
        wg = tl.load(
            Wg_ptr + n_offs[:, None] * stride_wgn + k_offs[None, :] * stride_wgk,
            mask=n_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)

        # up 权重 tile [BLOCK_N, BLOCK_K]
        wu = tl.load(
            Wu_ptr + n_offs[:, None] * stride_wun + k_offs[None, :] * stride_wuk,
            mask=n_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)

        gate_acc += tl.sum(wg * x[None, :], axis=1)
        up_acc   += tl.sum(wu * x[None, :], axis=1)

    # 加 bias（编译期常量分支，无 bias 时由编译器消除）
    if HAS_BIAS:
        gate_acc += tl.load(Bg_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        up_acc   += tl.load(Bu_ptr + n_offs, mask=n_mask, other=0.0).to(tl.float32)

    # silu(gate) * up，全程在寄存器内完成，不写回 HBM
    gate_act = gate_acc * (1.0 / (1.0 + tl.exp(-gate_acc)))
    out = gate_act * up_acc

    tl.store(
        O_ptr + b_idx * stride_ob + n_offs * stride_on,
        out.to(tl.float16),
        mask=n_mask,
    )


def swiglu_fused_gemv(
    x:           torch.Tensor,        # [B, K] fp16
    gate_weight: torch.Tensor,        # [N, K] fp16  (Linear.weight)
    up_weight:   torch.Tensor,        # [N, K] fp16
    gate_bias:   torch.Tensor | None, # [N] fp16 或 None
    up_bias:     torch.Tensor | None, # [N] fp16 或 None
) -> torch.Tensor:                    # [B, N] fp16
    """
    Fused decode GEMV：gate_proj + up_proj + silu + elementwise-mul。
    中间结果不写回 HBM，输入 x 只读一次。
    """
    B, K = x.shape
    N    = gate_weight.shape[0]
    out  = torch.empty(B, N, dtype=torch.float16, device=x.device)

    has_bias   = gate_bias is not None
    _gate_bias = gate_bias if has_bias else torch.empty(0, dtype=torch.float16, device=x.device)
    _up_bias   = up_bias   if has_bias else torch.empty(0, dtype=torch.float16, device=x.device)

    grid = (B, triton.cdiv(N, _SWIGLU_BLOCK_N))
    _swiglu_fused_gemv_kernel[grid](
        x,           x.stride(0),            x.stride(1),
        gate_weight, gate_weight.stride(0),   gate_weight.stride(1),
        up_weight,   up_weight.stride(0),     up_weight.stride(1),
        _gate_bias,
        _up_bias,
        out,         out.stride(0),           out.stride(1),
        K=K, N=N,
        HAS_BIAS=has_bias,
        BLOCK_K=_SWIGLU_BLOCK_K,
        BLOCK_N=_SWIGLU_BLOCK_N,
    )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Fused RMSNorm kernel
# ══════════════════════════════════════════════════════════════════════════════
#
# 传统流程（4 次独立 kernel）：
#   variance = x.pow(2).mean(-1, keepdim=True)   # pow + reduce
#   x = x * torch.rsqrt(variance + eps)           # rsqrt + mul
#   return weight * x                             # mul
#
# 融合后（1 次 kernel）：
#   - 单次遍历 H 维：累积 x² 之和 → 计算 inv_rms → 乘 weight
#   - 中间结果全在寄存器完成，不写回 HBM
#   - 每个 RMSNorm 减少 3 次 kernel launch
# ══════════════════════════════════════════════════════════════════════════════


@triton.jit
def _rms_norm_kernel(
    X_ptr, stride_xr, stride_xh,   # X: [rows, H] fp16
    W_ptr,                           # W: [H] fp16（learnable scale）
    O_ptr, stride_or_, stride_oh,   # O: [rows, H] fp16
    H,                               # hidden dim（runtime）
    eps,                             # variance_epsilon（runtime）
    BLOCK_H: tl.constexpr,          # >= H，须为 2 的幂次
):
    """
    grid = (rows,)，每个 program 负责一行 token 的 RMSNorm。
    公式：out = (x / rms(x)) * weight，全程 fp32 精度归一化，输出转 fp16。
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    # 加载 x，转 fp32
    x = tl.load(
        X_ptr + row * stride_xr + offs * stride_xh,
        mask=mask, other=0.0,
    ).to(tl.float32)

    # RMS = sqrt(mean(x²) + eps)，inv_rms = 1 / RMS
    var = tl.sum(x * x, axis=0) / H
    inv_rms = tl.math.rsqrt(var + eps)

    # 加载 learnable weight，计算输出
    w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    out = (x * inv_rms * w).to(tl.float16)

    tl.store(
        O_ptr + row * stride_or_ + offs * stride_oh,
        out,
        mask=mask,
    )


def fused_rms_norm(
    x: torch.Tensor,       # [..., H] fp16
    weight: torch.Tensor,  # [H] fp16
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    融合 RMSNorm：pow(2).mean + rsqrt + mul + weight_mul → 单个 Triton kernel。
    返回与 x 同 shape 的 fp16 tensor。
    """
    orig_shape = x.shape
    H = x.shape[-1]
    x_2d = x.reshape(-1, H).contiguous()
    rows = x_2d.shape[0]
    out = torch.empty_like(x_2d)

    BLOCK_H = triton.next_power_of_2(H)
    num_warps = 4 if BLOCK_H <= 2048 else 8
    _rms_norm_kernel[(rows,)](
        x_2d, x_2d.stride(0), x_2d.stride(1),
        weight.contiguous(),
        out,  out.stride(0),  out.stride(1),
        H=H, eps=eps,
        BLOCK_H=BLOCK_H,
        num_warps=num_warps,
    )
    return out.reshape(orig_shape)


# ══════════════════════════════════════════════════════════════════════════════
# Decode KV scatter kernel（CUDA-graph 兼容）
# ══════════════════════════════════════════════════════════════════════════════
#
# 作用：在 decode 阶段将新 token 的 K/V 写入 paged KV cache。
# 相比 Python 循环 + write_tokens()，全程使用 CUDA tensor 索引，
# 不涉及任何 Python int / Python list，可以被 CUDA graph 捕获。
#
# grid = (bsz, num_kv_heads)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _decode_kv_scatter_kernel(
    # K/V: [bsz, num_kv_heads, head_dim]  fp16
    K_ptr,  stride_kb, stride_kh,
    V_ptr,  stride_vb, stride_vh,
    # cache: [num_blocks, 2, num_kv_heads, block_size, head_dim]  fp16
    C_ptr,  stride_cb, stride_ckv, stride_ch, stride_cs,
    # 每条序列的物理块 ID 和块内偏移 [bsz]  int32
    Phys_ptr,
    Off_ptr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)   # batch index
    h = tl.program_id(1)   # kv_head index

    phys = tl.load(Phys_ptr + b).to(tl.int64)
    off  = tl.load(Off_ptr  + b).to(tl.int64)

    d_offs = tl.arange(0, HEAD_DIM)

    k = tl.load(K_ptr + b * stride_kb + h * stride_kh + d_offs)
    v = tl.load(V_ptr + b * stride_vb + h * stride_vh + d_offs)

    # cache[phys, 0, h, off, :] = k
    c_k_base = phys * stride_cb + 0 * stride_ckv + h * stride_ch + off * stride_cs
    # cache[phys, 1, h, off, :] = v
    c_v_base = phys * stride_cb + 1 * stride_ckv + h * stride_ch + off * stride_cs

    tl.store(C_ptr + c_k_base + d_offs, k)
    tl.store(C_ptr + c_v_base + d_offs, v)


def decode_kv_scatter(
    k: torch.Tensor,           # [bsz, num_kv_heads, head_dim]  fp16
    v: torch.Tensor,           # [bsz, num_kv_heads, head_dim]  fp16
    cache: torch.Tensor,       # [num_blocks, 2, num_kv_heads, block_size, head_dim]  fp16
    phys_blocks: torch.Tensor, # [bsz]  int32 — 各序列写入的物理块 ID
    blk_offsets: torch.Tensor, # [bsz]  int32 — 各序列在块内的偏移
) -> None:
    """
    CUDA-graph 兼容的 decode KV scatter。
    不含任何 Python int 索引，全部通过 CUDA tensor 传递物理位置。
    grid = (bsz, num_kv_heads)
    """
    bsz, H, D = k.shape
    HEAD_DIM = triton.next_power_of_2(D)
    grid = (bsz, H)
    _decode_kv_scatter_kernel[grid](
        k,     k.stride(0),     k.stride(1),
        v,     v.stride(0),     v.stride(1),
        cache, cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3),
        phys_blocks,
        blk_offsets,
        HEAD_DIM=HEAD_DIM,
        num_warps=4,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Prefill KV scatter kernel（mixed_mode stream 并行专用）
# ══════════════════════════════════════════════════════════════════════════════
#
# 作用：mixed_mode 中，将多条 prefill 序列的全部 token K/V 一次性 scatter 写入
#       paged KV cache，消除 Python for-loop（O(total_tokens) 次循环 → 1 次 kernel）。
#
# 输入索引张量（均由 CPU 侧 _build_prefill_scatter_indices() 构造）：
#   SrcSeq  [total_tokens] int32 — 该 token 属于哪条 prefill 序列（本地下标）
#   SrcTok  [total_tokens] int32 — 该 token 在 q_len 维度的位置（左 padding 偏移后）
#   DstPhys [total_tokens] int32 — 目标物理块 ID
#   DstOff  [total_tokens] int32 — 在物理块内的偏移
#
# grid = (total_tokens, num_kv_heads)
# ══════════════════════════════════════════════════════════════════════════════

@triton.jit
def _prefill_kv_scatter_kernel(
    # K/V: [prefill_bsz, num_kv_heads, q_len, head_dim]
    K_ptr,  stride_kb, stride_kh, stride_ks,
    V_ptr,  stride_vb, stride_vh, stride_vs,
    # cache: [num_blocks, 2, num_kv_heads, block_size, head_dim]
    C_ptr,  stride_cb, stride_ckv, stride_ch, stride_cs,
    # 索引张量
    SrcSeq_ptr,
    SrcTok_ptr,
    DstPhys_ptr,
    DstOff_ptr,
    HEAD_DIM: tl.constexpr,
):
    tok = tl.program_id(0)   # 全局 token 下标
    h   = tl.program_id(1)   # kv_head 下标

    src_seq  = tl.load(SrcSeq_ptr  + tok).to(tl.int64)
    src_tok  = tl.load(SrcTok_ptr  + tok).to(tl.int64)
    dst_phys = tl.load(DstPhys_ptr + tok).to(tl.int64)
    dst_off  = tl.load(DstOff_ptr  + tok).to(tl.int64)

    d = tl.arange(0, HEAD_DIM)

    k = tl.load(K_ptr + src_seq * stride_kb + h * stride_kh + src_tok * stride_ks + d)
    v = tl.load(V_ptr + src_seq * stride_vb + h * stride_vh + src_tok * stride_vs + d)

    c_k = C_ptr + dst_phys * stride_cb + 0 * stride_ckv + h * stride_ch + dst_off * stride_cs
    c_v = C_ptr + dst_phys * stride_cb + 1 * stride_ckv + h * stride_ch + dst_off * stride_cs

    tl.store(c_k + d, k)
    tl.store(c_v + d, v)


def prefill_kv_scatter(
    k: torch.Tensor,            # [prefill_bsz, num_kv_heads, q_len, head_dim]
    v: torch.Tensor,
    cache: torch.Tensor,        # [num_blocks, 2, num_kv_heads, block_size, head_dim]
    src_seq_idx: torch.Tensor,  # [total_tokens] int32
    src_tok_pos: torch.Tensor,  # [total_tokens] int32
    dst_phys: torch.Tensor,     # [total_tokens] int32
    dst_blk_off: torch.Tensor,  # [total_tokens] int32
) -> None:
    """
    混合批次 prefill KV scatter：将多序列多 token 的 K/V 一次性写入 paged cache。
    grid = (total_tokens, num_kv_heads)
    """
    total_tokens = src_seq_idx.shape[0]
    H = k.shape[1]   # num_kv_heads
    D = k.shape[3]   # head_dim
    HEAD_DIM = triton.next_power_of_2(D)
    grid = (total_tokens, H)
    _prefill_kv_scatter_kernel[grid](
        k, k.stride(0), k.stride(1), k.stride(2),
        v, v.stride(0), v.stride(1), v.stride(2),
        cache, cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3),
        src_seq_idx,
        src_tok_pos,
        dst_phys,
        dst_blk_off,
        HEAD_DIM=HEAD_DIM,
        num_warps=4,
    )
