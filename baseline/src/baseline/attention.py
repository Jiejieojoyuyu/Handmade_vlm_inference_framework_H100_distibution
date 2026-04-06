#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paged Attention 推理上下文与猴子补丁：
  PagedAttentionContext     —— 推理上下文（共享状态注入）
  _resolve_rope_fn()        —— 自动查找 apply_rotary_pos_emb
  _make_paged_forward()     —— 生成替换用的 forward 闭包
  _get_transformer_layers() —— 兼容多种模型取层列表
  install_paged_attention() —— 猴子补丁替换所有 self_attn.forward
"""

import importlib
import math
import torch
import torch.nn.functional as F

from .kv_cache import BlockAllocator, KVCachePool, SequenceState
from .triton_kernel import paged_attn_decode, flash_attn_prefill


# ══════════════════════════════════════════════════════════════════════════════
# PagedAttentionContext
# ══════════════════════════════════════════════════════════════════════════════
class PagedAttentionContext:
    """
    推理循环中注入每层 attention 所需的共享状态。
    seq_states   : 每条序列一个 SequenceState（长度 = 当前 batch_size）
    prompt_lens  : prefill 阶段各序列实际 token 数（去掉 padding）
    is_prefill   : 由推理引擎在每次 forward 前切换
    kv_compressor: 可选的 KVCompressor 实例；None 表示不启用压缩
    """

    def __init__(
        self,
        kv_pool:        KVCachePool,
        allocator:      BlockAllocator,
        apply_rope_fn,
        kv_compressor=None,
    ):
        self.kv_pool            = kv_pool
        self.allocator          = allocator
        self.apply_rope_fn      = apply_rope_fn
        self.kv_compressor      = kv_compressor   # KVCompressor | None
        self.seq_states:        list[SequenceState] = []
        self.prompt_lens:       list[int]           = []
        self.is_prefill         = True
        self.decode_block_table = None
        self.decode_seq_lens    = None
        self.seq_modes:         list[str]           = []
        self.seq_decode_query_pos: list[int]        = []

    def reset_for_batch(self, batch_size: int) -> None:
        """释放旧序列，为新 batch 初始化 SequenceState 列表。"""
        for s in self.seq_states:
            s.release()
        self.seq_states = [
            SequenceState(self.allocator, self.kv_pool.block_size)
            for _ in range(batch_size)
        ]
        self.decode_block_table = None
        self.decode_seq_lens    = None
        self.seq_modes          = []
        self.seq_decode_query_pos = []
        if self.kv_compressor is not None:
            self.kv_compressor.reset_for_batch(batch_size)


# ══════════════════════════════════════════════════════════════════════════════
# RoPE 解析
# ══════════════════════════════════════════════════════════════════════════════
def _resolve_rope_fn(model):
    model_type = getattr(model.config, "model_type", "llama")
    for mod_name in (
        f"transformers.models.{model_type}.modeling_{model_type}",
        "transformers.models.llama.modeling_llama",
    ):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "apply_rotary_pos_emb"):
                return mod.apply_rotary_pos_emb
        except ModuleNotFoundError:
            continue
    raise ImportError(
        f"无法找到 apply_rotary_pos_emb（model_type={model_type}），请手动指定"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Forward 替换
# ══════════════════════════════════════════════════════════════════════════════
def _make_paged_forward(attn, ctx: PagedAttentionContext, layer_idx: int, head_dim_override: int = None, fuse_kv: bool = False, flash_prefill: bool = False):

    if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
        q_out = attn.q_proj.weight.shape[0]
        k_out = attn.k_proj.weight.shape[0]
        _head_dim = head_dim_override or getattr(attn, "head_dim", None)
        if _head_dim is None:
            raise RuntimeError("无法确定 head_dim，请通过 head_dim_override 参数传入")
        _num_heads    = q_out // _head_dim
        _num_kv_heads = k_out // _head_dim
    elif hasattr(attn, "c_attn"):
        hidden        = attn.c_attn.weight.shape[1]
        _head_dim     = head_dim_override or getattr(attn, "head_dim", 64)
        _num_heads    = hidden // _head_dim
        _num_kv_heads = _num_heads
    else:
        raise RuntimeError(f"无法推断 attention head 参数: {type(attn)}")

    # 预拼接 KV 投影权重：k_proj + v_proj → 一次 F.linear 完成，减少 1 次权重读
    _fused_kv_weight = None
    _fused_kv_bias   = None
    if fuse_kv and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        _fused_kv_weight = torch.cat(
            [attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0
        )  # [2 * kv_out, hidden_size]
        if attn.k_proj.bias is not None:
            _fused_kv_bias = torch.cat(
                [attn.k_proj.bias.data, attn.v_proj.bias.data]
            )

    def paged_forward(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape

        # ── QKV 投影 ──────────────────────────────────────────────────────────
        if hasattr(attn, "q_proj"):
            q = attn.q_proj(hidden_states)
            if _fused_kv_weight is not None:
                # 融合 KV 投影：一次 GEMV 替代两次，减少 1 次权重矩阵读取
                kv = F.linear(hidden_states, _fused_kv_weight, _fused_kv_bias)
                k, v = kv.split(_num_kv_heads * _head_dim, dim=-1)
            else:
                k = attn.k_proj(hidden_states)
                v = attn.v_proj(hidden_states)
        elif hasattr(attn, "c_attn"):
            qkv = attn.c_attn(hidden_states)
            kv_size = _num_kv_heads * _head_dim
            q, k, v = qkv.split([_num_heads * _head_dim, kv_size, kv_size], dim=-1)
        else:
            raise RuntimeError(f"无法识别 attention 投影方式: {type(attn)}")

        # [bsz, q_len, num_heads*hd] → [bsz, num_heads, q_len, hd]
        q = q.view(bsz, q_len, _num_heads,    _head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, _num_kv_heads, _head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, _num_kv_heads, _head_dim).transpose(1, 2)

        # ── RoPE ──────────────────────────────────────────────────────────────
        # 新版 HF（≥4.38）在 DecoderLayer 预计算并以 position_embeddings 传入；
        # 旧版在 attn 内部通过 rotary_emb + position_ids 计算。
        position_embeddings = kwargs.get("position_embeddings", None)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = ctx.apply_rope_fn(q, k, cos, sin)
        elif hasattr(attn, "rotary_emb") and position_ids is not None:
            cos, sin = attn.rotary_emb(v, position_ids)
            q, k = ctx.apply_rope_fn(q, k, cos, sin)

        # ── KV Cache 写入 & Attention 计算 ────────────────────────────────────
        pool = ctx.kv_pool

        mixed_mode = len(ctx.seq_modes) == bsz and any(
            mode in ("prefill", "decode") for mode in ctx.seq_modes
        )

        if mixed_mode:
            out = torch.zeros_like(q)
            prefill_ids = [i for i, mode in enumerate(ctx.seq_modes) if mode == "prefill"]
            decode_ids = [i for i, mode in enumerate(ctx.seq_modes) if mode == "decode"]

            if prefill_ids:
                q_prefill = q[prefill_ids]
                k_prefill = k[prefill_ids]
                v_prefill = v[prefill_ids]
                prefill_lens = [ctx.prompt_lens[i] for i in prefill_ids]

                for local_idx, b in enumerate(prefill_ids):
                    actual_len = prefill_lens[local_idx]
                    start_pos = q_len - actual_len
                    k_b = k_prefill[local_idx, :, start_pos:, :].permute(1, 0, 2).contiguous()
                    v_b = v_prefill[local_idx, :, start_pos:, :].permute(1, 0, 2).contiguous()
                    pool.write_tokens(layer_idx, k_b, v_b, ctx.seq_states[b].block_table, 0)

                if flash_prefill and _head_dim in (32, 64, 128):
                    actual_lens_t = torch.tensor(
                        prefill_lens, dtype=torch.int32, device=hidden_states.device
                    )
                    out_prefill = flash_attn_prefill(
                        q_prefill, k_prefill, v_prefill, actual_lens_t
                    )
                else:
                    if _num_heads != _num_kv_heads:
                        ratio = _num_heads // _num_kv_heads
                        k_attn = k_prefill.repeat_interleave(ratio, dim=1)
                        v_attn = v_prefill.repeat_interleave(ratio, dim=1)
                    else:
                        k_attn, v_attn = k_prefill, v_prefill

                    if attention_mask is not None:
                        out_prefill = F.scaled_dot_product_attention(
                            q_prefill, k_attn, v_attn, attn_mask=attention_mask[prefill_ids]
                        )
                    else:
                        out_prefill = F.scaled_dot_product_attention(
                            q_prefill, k_attn, v_attn, is_causal=True
                        )

                out[prefill_ids] = out_prefill

            if decode_ids:
                dec_bsz = len(decode_ids)
                q_decode = torch.zeros(
                    dec_bsz, _num_heads, _head_dim, dtype=q.dtype, device=q.device
                )
                max_blocks = max(
                    math.ceil((ctx.seq_states[b].seq_len + 1) / pool.block_size)
                    for b in decode_ids
                )
                bt_padded = torch.zeros(
                    dec_bsz, max_blocks, dtype=torch.int32, device=hidden_states.device
                )
                sl_tensor = torch.zeros(
                    dec_bsz, dtype=torch.int32, device=hidden_states.device
                )
                decode_qpos = (
                    ctx.seq_decode_query_pos
                    if len(ctx.seq_decode_query_pos) == bsz
                    else [q_len - 1] * bsz
                )

                for local_idx, b in enumerate(decode_ids):
                    s = ctx.seq_states[b]
                    new_pos = s.seq_len
                    q_pos = decode_qpos[b]
                    q_decode[local_idx] = q[b, :, q_pos, :]
                    k_b = k[b, :, q_pos:q_pos + 1, :].permute(1, 0, 2).contiguous()
                    v_b = v[b, :, q_pos:q_pos + 1, :].permute(1, 0, 2).contiguous()
                    pool.write_tokens(layer_idx, k_b, v_b, s.block_table, new_pos)

                    sl_tensor[local_idx] = new_pos + 1
                    n_blks = len(s.block_table)
                    if n_blks > 0:
                        bt_padded[local_idx, :n_blks] = torch.tensor(
                            s.block_table, dtype=torch.int32, device=hidden_states.device
                        )

                out_decode = paged_attn_decode(
                    q_decode,
                    pool.layer_cache(layer_idx),
                    bt_padded,
                    sl_tensor,
                )
                for local_idx, b in enumerate(decode_ids):
                    q_pos = decode_qpos[b]
                    out[b, :, q_pos, :] = out_decode[local_idx]

        elif ctx.is_prefill:
            # 左 padding：实际 token 位于序列末尾，只写有效 token 的 K/V
            for b in range(bsz):
                actual_len = ctx.prompt_lens[b]
                start_pos  = q_len - actual_len   # 左 padding 偏移
                k_b = k[b, :, start_pos:, :].permute(1, 0, 2).contiguous()
                v_b = v[b, :, start_pos:, :].permute(1, 0, 2).contiguous()
                pool.write_tokens(layer_idx, k_b, v_b,
                                  ctx.seq_states[b].block_table, 0)

            # ── KV 重要性评分（SnapKV 风格，仅在启用压缩时）────────────────────
            # 使用末尾 recent_size 个 query 对所有 key 的注意力分数估计 token 重要性。
            # 该步骤与主 attention 计算独立，不影响输出结果。
            if ctx.kv_compressor is not None:
                compressor = ctx.kv_compressor
                window = min(compressor.recent_size, q_len)
                q_win  = q[:, :, -window:, :]                    # [bsz, nh, window, hd]

                # GQA 展开（评分阶段）
                if _num_heads != _num_kv_heads:
                    ratio  = _num_heads // _num_kv_heads
                    k_sc   = k.repeat_interleave(ratio, dim=1)   # [bsz, nh, q_len, hd]
                else:
                    k_sc = k

                scale    = 1.0 / math.sqrt(_head_dim)
                # [bsz, nh, window, q_len]
                sc_logit = torch.matmul(q_win, k_sc.transpose(-2, -1)) * scale
                sc_attn  = torch.softmax(sc_logit, dim=-1)       # [bsz, nh, window, q_len]

                with torch.no_grad():
                    compressor.accumulate_attn_scores(
                        sc_attn.detach(), ctx.prompt_lens
                    )

            # ── Prefill attention 计算 ────────────────────────────────────────
            if flash_prefill and _head_dim in (32, 64, 128):
                # Triton Flash Attention：GQA 在 kernel 内处理，无需展开 KV；
                # 左 padding 通过 actual_lens 动态 mask，无需外部 attention_mask。
                actual_lens_t = torch.tensor(
                    ctx.prompt_lens, dtype=torch.int32, device=hidden_states.device
                )
                out = flash_attn_prefill(q, k, v, actual_lens_t)
            else:
                # 回退：扩展 KV 支持 GQA，用 PyTorch SDPA
                if _num_heads != _num_kv_heads:
                    ratio  = _num_heads // _num_kv_heads
                    k_attn = k.repeat_interleave(ratio, dim=1)
                    v_attn = v.repeat_interleave(ratio, dim=1)
                else:
                    k_attn, v_attn = k, v

                if attention_mask is not None:
                    out = F.scaled_dot_product_attention(
                        q, k_attn, v_attn, attn_mask=attention_mask)
                else:
                    out = F.scaled_dot_product_attention(
                        q, k_attn, v_attn, is_causal=True)

        else:
            # ── Decode：纯 CUDA tensor 操作写入 KV cache，兼容 CUDA graph ──
            bt_padded = ctx.decode_block_table
            sl_tensor = ctx.decode_seq_lens

            if bt_padded is None or sl_tensor is None:
                # 首次 decode（未启用预分配元数据时的 fallback）
                max_blocks = max(
                    math.ceil((ctx.seq_states[b].seq_len + 1) / pool.block_size)
                    for b in range(bsz)
                )
                bt_padded = torch.zeros(
                    bsz, max_blocks, dtype=torch.int32, device=hidden_states.device
                )
                sl_tensor = torch.zeros(bsz, dtype=torch.int32, device=hidden_states.device)
                for b in range(bsz):
                    s = ctx.seq_states[b]
                    sl_tensor[b] = s.seq_len + 1
                    n_blks = len(s.block_table)
                    if n_blks > 0:
                        bt_padded[b, :n_blks] = torch.tensor(
                            s.block_table, dtype=torch.int32, device=hidden_states.device
                        )

            # ── CUDA-graph 兼容的 KV 写入 ──────────────────────────────────
            write_pos = (sl_tensor - 1).long()
            blk_idx   = write_pos // pool.block_size
            blk_off   = (write_pos % pool.block_size).to(torch.int32)
            arange_b  = torch.arange(bsz, dtype=torch.long,
                                     device=hidden_states.device)
            phys      = bt_padded[arange_b, blk_idx].to(torch.int32)

            pool.scatter_decode_kv(
                layer_idx,
                k[:, :, 0, :].contiguous(),
                v[:, :, 0, :].contiguous(),
                phys,
                blk_off,
            )

            q1   = q.squeeze(2)   # [bsz, num_heads, head_dim]
            out1 = paged_attn_decode(
                q1,
                pool.layer_cache(layer_idx),
                bt_padded,
                sl_tensor,
            )
            out = out1.unsqueeze(2)   # [bsz, num_heads, 1, head_dim]

        # ── 输出投影 ───────────────────────────────────────────────────────────
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        if hasattr(attn, "o_proj"):
            out = attn.o_proj(out)
        elif hasattr(attn, "c_proj"):
            out = attn.c_proj(out)

        return out, None

    return paged_forward


def _get_transformer_layers(model):
    inner = model.model if hasattr(model, "model") else model
    for attr in ("layers", "h", "blocks"):
        if hasattr(inner, attr):
            return getattr(inner, attr)
    raise RuntimeError("无法找到 Transformer 层列表，请手动适配 _get_transformer_layers")


def install_paged_attention(
    model,
    ctx: PagedAttentionContext,
    fuse_kv:       bool = False,
    flash_prefill: bool = False,
) -> None:
    cfg      = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    layers   = _get_transformer_layers(model)
    for idx, layer in enumerate(layers):
        layer.self_attn.forward = _make_paged_forward(
            layer.self_attn, ctx, idx,
            head_dim_override=head_dim,
            fuse_kv=fuse_kv,
            flash_prefill=flash_prefill,
        )
    tags = []
    if fuse_kv:       tags.append("Fused KV proj")
    if flash_prefill: tags.append("Flash Attention prefill")
    tag_str = (" + " + " + ".join(tags)) if tags else ""
    print(f"[INFO] 已替换 {len(layers)} 个 attention 层 → PagedAttention (head_dim={head_dim}{tag_str})")
