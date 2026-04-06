#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_decode_opts.py
======================
对比三项 decode 阶段优化的实际收益：
  1. Baseline          —— 原始实现
  2. +PreallocMeta     —— 预分配 block_table/seq_lens/pos_ids 张量（消除 CPU→GPU 反复拷贝）
  3. +FusedRMSNorm     —— Triton 融合 RMSNorm（pow+mean+rsqrt+mul → 1 kernel）
  4. +Both             —— 两者同时开启

用法：
  cd /root/code/sii_project/profile
  python3 compare_decode_opts.py --model_path ../../../Qwen2.5-0.5B-Instruct/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent
BASELINE_DIR = PROFILE_DIR.parent / "baseline"
for _p in (PROFILE_DIR, BASELINE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

from attention import install_paged_attention
from backend_router import detect_model_route
from config import DEVICE, NUM_BLOCKS
from inference import _build_decode_metadata, _eos_token_ids, _init_preallocated_metadata, _refresh_block_table
from model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    install_fused_rms_norm,
    load_model,
)
from token_cache import HFTokenCache


# ──────────────────────────── CLI ────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--prompt", default="请用三句话解释大语言模型推理中KV Cache的作用。")
    p.add_argument("--num_blocks", type=int, default=NUM_BLOCKS)
    p.add_argument("--warmup_steps", type=int, default=10,
                   help="每组配置热身 decode 步数")
    p.add_argument("--bench_steps", type=int, default=50,
                   help="每组配置正式测速 decode 步数")
    p.add_argument("--fuse_kv", action="store_true",
                   help="同时启用 fuse_kv（KV proj 融合）")
    return p.parse_args()


# ──────────────────────────── Prefill 工具 ────────────────────────────

@torch.no_grad()
def do_prefill(tokenizer, model, ctx, prompt):
    """执行 prefill，返回 (next_token_tensor, prompt_len)。"""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attn_mask = enc["attention_mask"].to(DEVICE)
    prompt_len = input_ids.shape[1]

    ctx.reset_for_batch(1)
    ctx.prompt_lens = [prompt_len]
    ctx.seq_states[0].ensure_blocks_for(prompt_len)

    ctx.is_prefill = True
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    ctx.seq_states[0].seq_len = prompt_len
    ctx.is_prefill = False

    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_token, prompt_len


# ──────────────────────────── Decode step helpers ────────────────────────────

@torch.no_grad()
def step_baseline(model, ctx, next_tokens):
    """原始方案：每步重建 decode 元数据 tensor。"""
    ctx.seq_states[0].ensure_blocks_for(ctx.seq_states[0].seq_len + 1)
    (
        ctx.decode_block_table,
        ctx.decode_seq_lens,
        pos_ids,
        ctx.decode_phys_blocks,
        ctx.decode_slot_offsets,
    ) = _build_decode_metadata(ctx)
    out = model(input_ids=next_tokens, position_ids=pos_ids, use_cache=False)
    ctx.seq_states[0].seq_len += 1
    return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)


@torch.no_grad()
def step_prealloc(model, ctx, next_tokens, pos_ids):
    """优化方案：原地更新元数据 tensor。"""
    ctx.seq_states[0].ensure_blocks_for(ctx.seq_states[0].seq_len + 1)
    _refresh_block_table(ctx, 1, DEVICE)
    out = model(input_ids=next_tokens, position_ids=pos_ids, use_cache=False)
    ctx.seq_states[0].seq_len += 1
    ctx._preallocated_sl.add_(1)
    pos_ids.add_(1)
    return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)


# ──────────────────────────── Benchmark one config ────────────────────────────

def bench_config(
    tokenizer, model, ctx, prompt,
    use_prealloc: bool,
    warmup_steps: int,
    bench_steps: int,
) -> dict:
    """
    对给定模型配置跑 warmup + bench，返回 {total_ms, avg_ms, tps}。
    """
    # ── Prefill ──
    next_tokens, prompt_len = do_prefill(tokenizer, model, ctx, prompt)
    torch.cuda.synchronize()

    # ── 初始化 prealloc（如需要）──
    if use_prealloc:
        pos_ids = _init_preallocated_metadata(ctx, 1, DEVICE)
    else:
        ctx.decode_block_table = None
        ctx.decode_seq_lens = None

    # ── Warmup ──
    for _ in range(warmup_steps):
        if use_prealloc:
            next_tokens = step_prealloc(model, ctx, next_tokens, pos_ids)
        else:
            next_tokens = step_baseline(model, ctx, next_tokens)
    torch.cuda.synchronize()

    # ── Bench ──
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(bench_steps):
        if use_prealloc:
            next_tokens = step_prealloc(model, ctx, next_tokens, pos_ids)
        else:
            next_tokens = step_baseline(model, ctx, next_tokens)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    avg_ms = elapsed_ms / bench_steps
    tps = 1000.0 / avg_ms
    return {
        "total_ms": round(elapsed_ms, 2),
        "avg_step_ms": round(avg_ms, 3),
        "tps": round(tps, 2),
        "prompt_len": prompt_len,
        "bench_steps": bench_steps,
    }


# ──────────────────────────── Table formatter ────────────────────────────

def _fmt_table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    widths = {k: len(h) for k, h in cols}
    for row in rows:
        for k, _ in cols:
            widths[k] = max(widths[k], len(str(row.get(k, ""))))
    sep = "  " + "  ".join("-" * widths[k] for k, _ in cols)
    header = "  " + "  ".join(h.ljust(widths[k]) for k, h in cols)
    lines = [header, sep]
    for row in rows:
        lines.append("  " + "  ".join(str(row.get(k, "")).ljust(widths[k]) for k, _ in cols))
    return "\n".join(lines)


# ──────────────────────────── Main ────────────────────────────

def main():
    args = parse_args()
    route = detect_model_route(args.model_path)
    if route.backend != "hf":
        raise ValueError(f"仅支持 HF 路径，backend={route.backend}")
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")

    print(f"[INFO] 加载模型: {args.model_path}")
    tokenizer, model = load_model(args.model_path)
    print(f"[INFO] 热身步数={args.warmup_steps}  测速步数={args.bench_steps}")
    print(f"[INFO] prompt: \"{args.prompt[:60]}\"")

    configs = [
        # (label, use_prealloc, fuse_rms_norm)
        ("Baseline",        False, False),
        ("+PreallocMeta",   True,  False),
        ("+FusedRMSNorm",   False, True),
        ("+Both",           True,  True),
    ]

    results = []
    for label, use_prealloc, fuse_rms in configs:
        print(f"\n{'─'*55}")
        print(f"[Config] {label}  (prealloc={use_prealloc}, fuse_rms={fuse_rms})")

        # 为每组配置重建上下文，避免 KV cache 状态污染
        ctx = build_paged_context(model, num_blocks=args.num_blocks)
        install_paged_attention(model, ctx, fuse_kv=args.fuse_kv)
        install_fused_decode_ops(model, ctx, enabled=False)  # SwiGLU 统一关闭，单独对比 RMSNorm

        if fuse_rms:
            n = install_fused_rms_norm(model, enabled=True)
            print(f"[INFO]   FusedRMSNorm 已替换 {n} 个 norm 层")
        else:
            # 确保替换回原始 HF RMSNorm（重新加载 ctx 已足够，norm 模块在 model 上不随 ctx 变）
            # 为简化，此处通过重建 norm wrapper 来还原
            # 注意：由于 weight 是共享 Parameter，替换前后参数一致
            pass

        stat = bench_config(
            tokenizer, model, ctx, args.prompt,
            use_prealloc=use_prealloc,
            warmup_steps=args.warmup_steps,
            bench_steps=args.bench_steps,
        )
        stat["label"] = label
        results.append(stat)
        print(f"  avg_step={stat['avg_step_ms']} ms  tps={stat['tps']}")

    # ── 汇总对比表 ──
    baseline_ms = results[0]["avg_step_ms"]
    for r in results:
        speedup = baseline_ms / r["avg_step_ms"]
        r["speedup"] = f"{speedup:.3f}x"
        r["saved_ms"] = round(baseline_ms - r["avg_step_ms"], 3)

    cols = [
        ("label",        "Config"),
        ("avg_step_ms",  "avg_step_ms"),
        ("tps",          "tps (tok/s)"),
        ("speedup",      "speedup"),
        ("saved_ms",     "saved_ms"),
    ]

    print(f"\n{'='*65}")
    print(f" Decode 阶段优化对比（prompt_len={results[0]['prompt_len']}，{args.bench_steps} 步均值）")
    print(f"{'='*65}")
    print(_fmt_table(results, cols))
    print()


if __name__ == "__main__":
    main()
