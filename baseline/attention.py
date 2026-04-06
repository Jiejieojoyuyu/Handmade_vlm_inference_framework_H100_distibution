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

from kv_cache import BlockAllocator, KVCachePool, SequenceState
from triton_kernel import paged_attn_decode, flash_attn_prefill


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
        self.decode_phys_blocks = None
        self.decode_slot_offsets = None
        self.seq_modes:         list[str]           = []
        self.seq_decode_query_pos: list[int]        = []
        # CUDA stream 并行：prefill 与 decode attention 并发执行
        self.stream_parallel_attn: bool             = False
        self.prefill_stream: "torch.cuda.Stream | None" = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )
        self.decode_stream: "torch.cuda.Stream | None" = (
            torch.cuda.Stream() if torch.cuda.is_available() else None
        )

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
        self.decode_phys_blocks = None
        self.decode_slot_offsets = None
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
def _make_paged_forward(
    attn,
    ctx: PagedAttentionContext,
    layer_idx: int,
    head_dim_override: int = None,
    fuse_kv: bool = False,
    fuse_qkv: bool = False,
    flash_prefill: bool = False,
):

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
    _fused_qkv_weight = None
    _fused_qkv_bias = None
    if fuse_kv and hasattr(attn, "k_proj") and hasattr(attn, "v_proj"):
        _fused_kv_weight = torch.cat(
            [attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0
        )  # [2 * kv_out, hidden_size]
        if attn.k_proj.bias is not None:
            _fused_kv_bias = torch.cat(
                [attn.k_proj.bias.data, attn.v_proj.bias.data]
            )

    if (
        fuse_qkv
        and hasattr(attn, "q_proj")
        and hasattr(attn, "k_proj")
        and hasattr(attn, "v_proj")
    ):
        _fused_qkv_weight = torch.cat(
            [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data],
            dim=0,
        )
        if attn.q_proj.bias is not None:
            _fused_qkv_bias = torch.cat(
                [attn.q_proj.bias.data, attn.k_proj.bias.data, attn.v_proj.bias.data]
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
            if _fused_qkv_weight is not None:
                qkv = F.linear(hidden_states, _fused_qkv_weight, _fused_qkv_bias)
                kv_size = _num_kv_heads * _head_dim
                q, k, v = qkv.split([_num_heads * _head_dim, kv_size, kv_size], dim=-1)
            else:
                q = attn.q_proj(hidden_states)
            if _fused_qkv_weight is None and _fused_kv_weight is not None:
                # 融合 KV 投影：一次 GEMV 替代两次，减少 1 次权重矩阵读取
                kv = F.linear(hidden_states, _fused_kv_weight, _fused_kv_bias)
                k, v = kv.split(_num_kv_heads * _head_dim, dim=-1)
            elif _fused_qkv_weight is None:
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

            decode_qpos = (
                ctx.seq_decode_query_pos
                if len(ctx.seq_decode_query_pos) == bsz
                else [q_len - 1] * bsz
            )

            can_stream = (
                ctx.stream_parallel_attn
                and ctx.prefill_stream is not None
                and ctx.decode_stream is not None
                and bool(prefill_ids)
                and bool(decode_ids)
            )

            if can_stream:
                # ── 并行路径：prefill / decode attention 各跑独立 CUDA stream ──
                #
                # 关键正确性保证：
                #   1. 两个 stream 先 wait 默认 stream（等 QKV 投影完成）
                #   2. prefill 和 decode 写入不同序列的物理块，无数据竞争
                #   3. 最后 default stream wait 两个 stream，再做结果合并

                # ── CPU 侧预计算（无 GPU kernel，O(prefill_bsz + decode_bsz) 循环）──
                prefill_lens = [ctx.prompt_lens[i] for i in prefill_ids]
                dev = hidden_states.device

                # prefill scatter 索引：将逐 token Python 循环下沉到一次 Triton kernel
                _segs: list[tuple] = []
                for local_idx, b in enumerate(prefill_ids):
                    actual_len = prefill_lens[local_idx]
                    start_pos  = q_len - actual_len
                    s          = ctx.seq_states[b]
                    n_blks     = math.ceil(actual_len / pool.block_size)
                    tok_local  = torch.arange(actual_len, dtype=torch.int32, device=dev)
                    bt         = torch.tensor(s.block_table[:n_blks], dtype=torch.int32, device=dev)
                    phys       = bt[(tok_local // pool.block_size).long()]
                    _segs.append((
                        torch.full((actual_len,), local_idx, dtype=torch.int32, device=dev),
                        (start_pos + tok_local).to(torch.int32),
                        phys,
                        (tok_local % pool.block_size).to(torch.int32),
                    ))
                pf_src_seq = torch.cat([s[0] for s in _segs])
                pf_src_tok = torch.cat([s[1] for s in _segs])
                pf_dst_phy = torch.cat([s[2] for s in _segs])
                pf_dst_off = torch.cat([s[3] for s in _segs])

                # decode scatter 索引
                dec_bsz = len(decode_ids)
                dec_new_pos_list = [ctx.seq_states[b].seq_len for b in decode_ids]
                dec_phys_list    = [
                    ctx.seq_states[b].block_table[dec_new_pos_list[i] // pool.block_size]
                    for i, b in enumerate(decode_ids)
                ]
                dec_phys    = torch.tensor(dec_phys_list, dtype=torch.int32, device=dev)
                dec_new_pos = torch.tensor(dec_new_pos_list, dtype=torch.int32, device=dev)
                dec_blk_off = (dec_new_pos % pool.block_size).to(torch.int32)
                sl_tensor   = (dec_new_pos + 1).to(torch.int32)

                max_blocks = max(
                    math.ceil((ctx.seq_states[b].seq_len + 1) / pool.block_size)
                    for b in decode_ids
                )
                bt_padded = torch.zeros(dec_bsz, max_blocks, dtype=torch.int32, device=dev)
                for local_idx, b in enumerate(decode_ids):
                    s = ctx.seq_states[b]
                    n = len(s.block_table)
                    if n > 0:
                        bt_padded[local_idx, :n] = torch.tensor(
                            s.block_table, dtype=torch.int32, device=dev
                        )

                # ── GPU：让两个 stream 等待默认 stream（确保 QKV 投影已提交）──
                ctx.prefill_stream.wait_stream(torch.cuda.current_stream())
                ctx.decode_stream.wait_stream(torch.cuda.current_stream())

                # ── GPU：prefill stream ──
                with torch.cuda.stream(ctx.prefill_stream):
                    q_prefill = q[prefill_ids]
                    k_prefill = k[prefill_ids]
                    v_prefill = v[prefill_ids]

                    # 一次 Triton kernel 写完所有 prefill token 的 KV
                    pool.write_prefill_batch(
                        layer_idx, k_prefill, v_prefill,
                        pf_src_seq, pf_src_tok, pf_dst_phy, pf_dst_off,
                    )

                    if flash_prefill and _head_dim in (32, 64, 128):
                        actual_lens_t = torch.tensor(
                            prefill_lens, dtype=torch.int32, device=dev
                        )
                        out_prefill = flash_attn_prefill(
                            q_prefill, k_prefill, v_prefill, actual_lens_t
                        )
                    else:
                        if _num_heads != _num_kv_heads:
                            ratio  = _num_heads // _num_kv_heads
                            k_attn = k_prefill.repeat_interleave(ratio, dim=1)
                            v_attn = v_prefill.repeat_interleave(ratio, dim=1)
                        else:
                            k_attn, v_attn = k_prefill, v_prefill
                        if attention_mask is not None:
                            out_prefill = F.scaled_dot_product_attention(
                                q_prefill, k_attn, v_attn,
                                attn_mask=attention_mask[prefill_ids],
                            )
                        else:
                            out_prefill = F.scaled_dot_product_attention(
                                q_prefill, k_attn, v_attn, is_causal=True
                            )

                # ── GPU：decode stream ──
                with torch.cuda.stream(ctx.decode_stream):
                    # 新 token 的 K/V：[dec_bsz, num_kv_heads, head_dim]
                    k_dec_new = torch.stack(
                        [k[b, :, decode_qpos[b], :] for b in decode_ids]
                    )
                    v_dec_new = torch.stack(
                        [v[b, :, decode_qpos[b], :] for b in decode_ids]
                    )
                    q_decode = torch.stack(
                        [q[b, :, decode_qpos[b], :] for b in decode_ids]
                    )

                    # 一次 Triton kernel scatter 写入新 token KV
                    pool.scatter_decode_kv(
                        layer_idx, k_dec_new, v_dec_new, dec_phys, dec_blk_off
                    )

                    out_decode = paged_attn_decode(
                        q_decode,
                        pool.layer_cache(layer_idx),
                        bt_padded,
                        sl_tensor,
                    )

                # ── 等待两路 stream 完成，结果归并到默认 stream ──
                torch.cuda.current_stream().wait_stream(ctx.prefill_stream)
                torch.cuda.current_stream().wait_stream(ctx.decode_stream)

                out[prefill_ids] = out_prefill
                for local_idx, b in enumerate(decode_ids):
                    out[b, :, decode_qpos[b], :] = out_decode[local_idx]

            else:
                # ── 串行路径（原始逻辑）──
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
            phys_blocks = ctx.decode_phys_blocks
            slot_offsets = ctx.decode_slot_offsets

            if phys_blocks is not None and slot_offsets is not None:
                pool.write_decode_tokens(
                    layer_idx,
                    k.squeeze(2).contiguous(),
                    v.squeeze(2).contiguous(),
                    phys_blocks,
                    slot_offsets,
                )
            else:
                for b in range(bsz):
                    s       = ctx.seq_states[b]
                    new_pos = s.seq_len          # 新 token 的逻辑位置

                    k_b = k[b, :, 0:1, :].permute(1, 0, 2).contiguous()
                    v_b = v[b, :, 0:1, :].permute(1, 0, 2).contiguous()
                    pool.write_tokens(layer_idx, k_b, v_b, s.block_table, new_pos)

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
            # write_pos[b] = sl_tensor[b] - 1  （新 token 的逻辑位置）
            # 全程使用 CUDA tensor 运算，无 Python int 索引
            write_pos = (sl_tensor - 1).long()                      # [bsz]
            blk_idx   = write_pos // pool.block_size                 # [bsz]
            blk_off   = (write_pos % pool.block_size).to(torch.int32)  # [bsz]
            arange_b  = torch.arange(bsz, dtype=torch.long,
                                     device=hidden_states.device)   # [bsz]
            phys      = bt_padded[arange_b, blk_idx].to(torch.int32)  # [bsz]

            # k/v: [bsz, num_kv_heads, 1, head_dim] → squeeze seq dim
            pool.scatter_decode_kv(
                layer_idx,
                k[:, :, 0, :].contiguous(),  # [bsz, num_kv_heads, head_dim]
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
    fuse_kv:              bool = False,
    fuse_qkv:             bool = False,
    flash_prefill:        bool = False,
    stream_parallel_attn: bool = False,
) -> None:
    cfg      = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    layers   = _get_transformer_layers(model)
    ctx.stream_parallel_attn = stream_parallel_attn
    for idx, layer in enumerate(layers):
        layer.self_attn.forward = _make_paged_forward(
            layer.self_attn, ctx, idx,
            head_dim_override=head_dim,
            fuse_kv=fuse_kv,
            fuse_qkv=fuse_qkv,
            flash_prefill=flash_prefill,
        )
    tags = []
    if fuse_kv:              tags.append("Fused KV proj")
    if fuse_qkv:             tags.append("Fused QKV proj")
    if flash_prefill:        tags.append("Flash Attention prefill")
    if stream_parallel_attn: tags.append("Stream-Parallel mixed attn")
    tag_str = (" + " + " + ".join(tags)) if tags else ""
    print(f"[INFO] 已替换 {len(layers)} 个 attention 层 → PagedAttention (head_dim={head_dim}{tag_str})")
