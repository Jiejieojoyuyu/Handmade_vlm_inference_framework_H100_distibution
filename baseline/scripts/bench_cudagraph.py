#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_cudagraph.py
==================
对比 decode 阶段有无 CUDA graph 的性能差异。

用法：
  cd scripts
  python bench_cudagraph.py --model_path /path/to/model
  python bench_cudagraph.py --model_path /path/to/model --fuse_decode --max_new_tokens 200
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bootstrap import setup_path
setup_path()

from baseline.attention import install_paged_attention
from baseline.config import DEVICE, MAX_NEW_TOKENS, NUM_BLOCKS
from baseline.inference import infer_batch
from baseline.model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    load_model,
)
from baseline.token_cache import HFTokenCache


WARMUP_PROMPTS = [
    "What is the capital of France?",
    "Explain the concept of machine learning in simple terms.",
]

BENCH_PROMPTS = [
    "Write a short poem about the ocean.",
    "What are the main differences between Python and JavaScript?",
    "Describe the water cycle in detail.",
    "What is quantum entanglement?",
    "How does photosynthesis work?",
]


def bench_run(tokenizer, model, ctx, prompts, max_new_tokens, use_cuda_graph, label):
    token_cache = HFTokenCache(tokenizer)
    latencies = []

    for prompt in prompts:
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        infer_batch(
            tokenizer, model, [prompt], ctx,
            token_cache=token_cache,
            max_new_tokens=max_new_tokens,
            use_cuda_graph=use_cuda_graph,
        )

        torch.cuda.synchronize()
        lat = (time.perf_counter() - t0) * 1000
        latencies.append(lat)

    avg_ms = sum(latencies) / len(latencies)
    p95_ms = sorted(latencies)[int(len(latencies) * 0.95)]
    print(f"  {label:<22s}  avg={avg_ms:8.1f} ms  p95={p95_ms:8.1f} ms  "
          f"(prompts={len(prompts)}, max_new_tokens={max_new_tokens})")
    return avg_ms


def run(args):
    print(f"\n[INFO] 加载模型: {args.model_path}")
    tokenizer, model = load_model(args.model_path)

    def make_ctx():
        ctx = build_paged_context(model, num_blocks=args.num_blocks)
        install_paged_attention(model, ctx, fuse_kv=args.fuse_decode)
        if args.fuse_decode:
            install_fused_decode_ops(model, ctx, enabled=True)
        return ctx

    # ── Warmup（两组都要 warmup，保证 Triton JIT 已编译）─────────────────
    print("[INFO] Warmup...")
    ctx = make_ctx()
    for p in WARMUP_PROMPTS:
        infer_batch(tokenizer, model, [p], ctx,
                    max_new_tokens=args.max_new_tokens, use_cuda_graph=False)
    # warmup with graph too
    ctx2 = make_ctx()
    for p in WARMUP_PROMPTS:
        infer_batch(tokenizer, model, [p], ctx2,
                    max_new_tokens=args.max_new_tokens, use_cuda_graph=True)
    torch.cuda.synchronize()

    print(f"\n{'='*62}")
    print(f"  CUDA graph benchmark  |  fuse_decode={args.fuse_decode}")
    print(f"{'='*62}")

    # ── 无 CUDA graph ─────────────────────────────────────────────────
    ctx_base = make_ctx()
    avg_base = bench_run(
        tokenizer, model, ctx_base,
        BENCH_PROMPTS, args.max_new_tokens,
        use_cuda_graph=False,
        label="baseline (no graph)",
    )

    # ── 有 CUDA graph ─────────────────────────────────────────────────
    ctx_graph = make_ctx()
    avg_graph = bench_run(
        tokenizer, model, ctx_graph,
        BENCH_PROMPTS, args.max_new_tokens,
        use_cuda_graph=True,
        label="CUDA graph",
    )

    speedup = avg_base / avg_graph
    print(f"\n  speedup: {speedup:.3f}x  ({'faster' if speedup > 1 else 'slower'})")
    print(f"{'='*62}\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--num_blocks", type=int, default=NUM_BLOCKS)
    p.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--fuse_decode", action="store_true",
                   help="同时启用 fused SwiGLU + fused KV proj")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
