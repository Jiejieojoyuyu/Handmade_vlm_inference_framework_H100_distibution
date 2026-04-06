#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_stream_parallel.py
========================
对比 mixed_mode attention 串行 vs CUDA stream 并行的收益。

测试场景：
  - N 个 prefill 序列（长度 prefill_len）+ M 个 decode 序列（历史长度 decode_kv_len）
  - 在单层 attention 上测 mixed_mode 的执行时间
  - 报告串行/并行耗时及加速比

用法：
  cd /root/code/sii_project/baseline
  python profile/bench_stream_parallel.py --model_path $MODEL_PATH
  python profile/bench_stream_parallel.py --model_path $MODEL_PATH \\
      --prefill_bsz 2 --decode_bsz 6 --prefill_len 512 --decode_kv_len 256
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from model_utils import build_paged_context, load_model
from attention import install_paged_attention
from kv_cache import SequenceState


DEVICE = "cuda"
WARMUP  = 10
REPEATS = 100


# ──────────────────────────────────────────────────────────────
# 构造混合 batch 的 forward 输入
# ──────────────────────────────────────────────────────────────

def _setup_mixed_batch(ctx, model_cfg, prefill_bsz, decode_bsz,
                       prefill_len, decode_kv_len, dtype):
    """向 ctx 注入混合批次元数据，并为 decode 序列预写 KV cache。"""
    pool      = ctx.kv_pool
    allocator = ctx.allocator
    bsz       = prefill_bsz + decode_bsz
    hidden    = model_cfg.hidden_size

    # 创建 SequenceState
    seq_states = [
        SequenceState(allocator, pool.block_size) for _ in range(bsz)
    ]

    # prefill：分配足够的块
    for i in range(prefill_bsz):
        seq_states[i].ensure_blocks_for(prefill_len)

    # decode：预先把历史 KV 填到 cache，模拟已经跑完了 prefill
    num_layers  = model_cfg.num_hidden_layers
    num_kv_heads = model_cfg.num_key_value_heads
    head_dim    = hidden // model_cfg.num_attention_heads
    for i in range(prefill_bsz, bsz):
        s = seq_states[i]
        s.ensure_blocks_for(decode_kv_len + 1)
        s.seq_len = decode_kv_len
        for layer_idx in range(num_layers):
            fake_k = torch.randn(decode_kv_len, num_kv_heads, head_dim,
                                 dtype=dtype, device=DEVICE)
            fake_v = torch.randn(decode_kv_len, num_kv_heads, head_dim,
                                 dtype=dtype, device=DEVICE)
            pool.write_tokens(layer_idx, fake_k, fake_v, s.block_table, 0)

    ctx.seq_states            = seq_states
    ctx.prompt_lens           = [prefill_len] * prefill_bsz + [1] * decode_bsz
    ctx.is_prefill            = True
    ctx.seq_modes             = ["prefill"] * prefill_bsz + ["decode"] * decode_bsz
    ctx.seq_decode_query_pos  = (
        [-1] * prefill_bsz + [prefill_len - 1] * decode_bsz
    )
    ctx.decode_block_table    = None
    ctx.decode_seq_lens       = None

    # 构造 input_ids：prefill 行完整，decode 行末列放 token
    input_ids     = torch.full((bsz, prefill_len), 1, dtype=torch.long, device=DEVICE)
    attention_mask = torch.ones((bsz, prefill_len), dtype=torch.long, device=DEVICE)
    for i in range(prefill_bsz, bsz):
        input_ids[i, :-1]      = 0
        attention_mask[i, :-1] = 0

    pos = torch.zeros((bsz, prefill_len), dtype=torch.long, device=DEVICE)
    for i in range(prefill_bsz):
        pos[i] = torch.arange(prefill_len, device=DEVICE)
    for i in range(prefill_bsz, bsz):
        s = seq_states[i]
        pos[i, -1] = s.seq_len

    return input_ids, attention_mask, pos, seq_states


def _release_states(seq_states):
    for s in seq_states:
        s.release()


# ──────────────────────────────────────────────────────────────
# 单次 benchmark（一个配置）
# ──────────────────────────────────────────────────────────────

def _bench_one(label, model, ctx, model_cfg, args, dtype):
    prefill_bsz   = args.prefill_bsz
    decode_bsz    = args.decode_bsz
    prefill_len   = args.prefill_len
    decode_kv_len = args.decode_kv_len

    latencies_ms = []

    for rep in range(WARMUP + REPEATS):
        input_ids, attention_mask, pos, seq_states = _setup_mixed_batch(
            ctx, model_cfg, prefill_bsz, decode_bsz, prefill_len, decode_kv_len, dtype
        )

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=pos,
                use_cache=False,
            )

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        _release_states(seq_states)

        if rep >= WARMUP:
            latencies_ms.append((t1 - t0) * 1000)

    lat = torch.tensor(latencies_ms)
    print(
        f"  [{label}]  mean={lat.mean():.2f} ms  "
        f"p50={lat.median():.2f} ms  "
        f"p95={lat.quantile(0.95):.2f} ms  "
        f"min={lat.min():.2f} ms"
    )
    return float(lat.mean())


# ──────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--prefill_bsz",   type=int, default=1,
                        help="混合批中 prefill 序列数")
    parser.add_argument("--decode_bsz",    type=int, default=4,
                        help="混合批中 decode 序列数")
    parser.add_argument("--prefill_len",   type=int, default=256,
                        help="prefill 序列长度（token 数）")
    parser.add_argument("--decode_kv_len", type=int, default=128,
                        help="decode 序列的历史 KV cache 长度")
    parser.add_argument("--num_blocks",    type=int, default=2048)
    args = parser.parse_args()

    print(f"\n=== bench_stream_parallel ===")
    print(f"  prefill_bsz={args.prefill_bsz}  decode_bsz={args.decode_bsz}")
    print(f"  prefill_len={args.prefill_len}  decode_kv_len={args.decode_kv_len}")
    print(f"  warmup={WARMUP}  repeats={REPEATS}")

    tokenizer, model = load_model(args.model_path)
    model_cfg = model.config
    dtype     = next(model.parameters()).dtype

    # ── 串行 ──
    print("\n[串行] 加载中…")
    ctx_serial = build_paged_context(model, num_blocks=args.num_blocks)
    install_paged_attention(model, ctx_serial,
                            stream_parallel_attn=False)
    mean_serial = _bench_one("serial  ", model, ctx_serial, model_cfg, args, dtype)

    # ── 并行 ──
    print("\n[并行] 加载中…")
    ctx_parallel = build_paged_context(model, num_blocks=args.num_blocks)
    install_paged_attention(model, ctx_parallel,
                            stream_parallel_attn=True)
    mean_parallel = _bench_one("parallel", model, ctx_parallel, model_cfg, args, dtype)

    speedup = mean_serial / mean_parallel if mean_parallel > 0 else float("inf")
    delta   = mean_serial - mean_parallel
    print(f"\n  加速比: {speedup:.3f}x  节省: {delta:+.2f} ms/step")

    if speedup < 1.0:
        print("  注：在当前规模下并行路径无收益（stream 调度开销 > overlap 收益）")
    elif speedup < 1.05:
        print("  注：收益在误差范围内，建议增大 prefill_len 或 decode_bsz 再测")
    else:
        print("  注：有明显收益，GPU SM 利用率提升")


if __name__ == "__main__":
    main()
