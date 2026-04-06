from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - import-time fallback
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=2, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=2),
            triton.Config({}, num_warps=4, num_stages=4),
            triton.Config({}, num_warps=8, num_stages=2),
        ],
        key=["HEAD_DIM", "BLOCK_SIZE", "GQA_RATIO"],
    )
    @triton.jit
    def _paged_decode_kernel_single(
        Q_ptr, stride_qb, stride_qh, stride_qd,
        KV_ptr, stride_kb, stride_k2, stride_kh, stride_ks, stride_kd,
        BT_ptr, stride_btb, stride_btn,
        SL_ptr,
        Out_ptr, stride_ob, stride_oh, stride_od,
        scale,
        HEAD_DIM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GQA_RATIO: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        head_idx = tl.program_id(1)
        kv_head = head_idx // GQA_RATIO

        offs_d = tl.arange(0, HEAD_DIM)
        offs_s = tl.arange(0, BLOCK_SIZE)
        q = tl.load(Q_ptr + batch_idx * stride_qb + head_idx * stride_qh + offs_d * stride_qd)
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
        tl.store(Out_ptr + batch_idx * stride_ob + head_idx * stride_oh + offs_d * stride_od, out)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, seq_len, head_dim)


def paged_attn_decode(
    q: torch.Tensor,
    layer_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sliding_window: int | None = None,
    q_to_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    gqa_ratio = _uniform_gqa_ratio(q, layer_cache, q_to_kv)
    if (
        not HAS_TRITON
        or q.device.type != "cuda"
        or layer_cache.device.type != "cuda"
        or sliding_window is not None
        or gqa_ratio is None
    ):
        return _torch_paged_attn_decode(
            q=q,
            layer_cache=layer_cache,
            block_table=block_table,
            seq_lens=seq_lens,
            sliding_window=sliding_window,
            q_to_kv=q_to_kv,
        )

    batch, num_heads, head_dim = q.shape
    block_size = layer_cache.shape[3]
    out = torch.empty_like(q)
    _paged_decode_kernel_single[(batch, num_heads)](
        q, q.stride(0), q.stride(1), q.stride(2),
        layer_cache,
        layer_cache.stride(0), layer_cache.stride(1),
        layer_cache.stride(2), layer_cache.stride(3), layer_cache.stride(4),
        block_table, block_table.stride(0), block_table.stride(1),
        seq_lens,
        out, out.stride(0), out.stride(1), out.stride(2),
        1.0 / math.sqrt(head_dim),
        HEAD_DIM=head_dim,
        BLOCK_SIZE=block_size,
        GQA_RATIO=gqa_ratio,
    )
    return out


def _torch_paged_attn_decode(
    *,
    q: torch.Tensor,
    layer_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    sliding_window: int | None,
    q_to_kv: torch.Tensor | None,
) -> torch.Tensor:
    outputs = []
    num_kv_heads = layer_cache.shape[2]
    if q_to_kv is None:
        q_to_kv = torch.arange(q.shape[1], device=q.device) // max(q.shape[1] // num_kv_heads, 1)
    else:
        q_to_kv = q_to_kv.to(device=q.device, dtype=torch.long)
    for row in range(q.shape[0]):
        seq_len = int(seq_lens[row].item())
        start = max(seq_len - sliding_window, 0) if sliding_window is not None else 0
        positions = list(range(start, seq_len))
        phys = torch.tensor(
            [int(block_table[row, p // layer_cache.shape[3]].item()) for p in positions],
            dtype=torch.long,
            device=q.device,
        )
        offs = torch.tensor(
            [p % layer_cache.shape[3] for p in positions],
            dtype=torch.long,
            device=q.device,
        )
        src = layer_cache[phys]
        offs = offs.view(-1, 1, 1, 1).expand(-1, 2, num_kv_heads, layer_cache.shape[-1])
        gathered = src.gather(3, offs.unsqueeze(3)).squeeze(3)
        k = gathered[:, 0].transpose(0, 1).unsqueeze(0).contiguous()
        v = gathered[:, 1].transpose(0, 1).unsqueeze(0).contiguous()
        q_row = q[row : row + 1].unsqueeze(2)
        k = k.index_select(1, q_to_kv)
        v = v.index_select(1, q_to_kv)
        attn = torch.matmul(q_row.float(), k.transpose(-1, -2).float()) / math.sqrt(q.shape[-1])
        probs = torch.softmax(attn, dim=-1).to(dtype=q.dtype)
        out = torch.matmul(probs, v).squeeze(2)
        outputs.append(out)
    return torch.cat(outputs, dim=0)


def _uniform_gqa_ratio(
    q: torch.Tensor,
    layer_cache: torch.Tensor,
    q_to_kv: torch.Tensor | None,
) -> int | None:
    num_heads = q.shape[1]
    num_kv_heads = layer_cache.shape[2]
    if q_to_kv is None:
        if num_heads % num_kv_heads != 0:
            return None
        return num_heads // num_kv_heads

    if q_to_kv.numel() != num_heads:
        return None
    q_to_kv = q_to_kv.to(device=q.device, dtype=torch.long)
    if num_heads % num_kv_heads != 0:
        return None
    gqa_ratio = num_heads // num_kv_heads
    expected = torch.arange(num_heads, device=q.device, dtype=torch.long) // gqa_ratio
    if torch.equal(q_to_kv, expected):
        return gqa_ratio
    return None
