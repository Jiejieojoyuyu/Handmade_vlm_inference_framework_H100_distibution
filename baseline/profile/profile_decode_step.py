#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
profile_decode_step.py
======================
只对 decode 阶段的**单步** forward 打 torch.profiler，精确统计每个算子的耗时。

流程：
  1. 加载模型，完成 prefill（构建 KV Cache 状态）
  2. 若干步 decode 热身（不 profile）
  3. 对第 warmup_decode+1 步 decode 打 profiler
  4. 按 device_total_ms 排序输出算子列表

用法：
  cd /root/code/sii_project/profile
  python profile_decode_step.py --model_path ../../../Qwen2.5-0.5B-Instruct/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent
BASELINE_DIR = PROFILE_DIR.parent / "baseline"
for _p in (PROFILE_DIR, BASELINE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

from attention import install_paged_attention, PagedAttentionContext
from backend_router import detect_model_route
from config import DEVICE, MAX_NEW_TOKENS, NUM_BLOCKS
from model_utils import build_paged_context, install_fused_decode_ops, install_torch_compile_ffn, load_model
from token_cache import HFTokenCache
from inference import _build_decode_metadata, _eos_token_ids


# ──────────────────────────── CLI ────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Decode 阶段单步算子 profiler")
    parser.add_argument("--model_path", required=True, help="模型本地路径")
    parser.add_argument("--prompt", default="请用三句话解释大语言模型推理中KV Cache的作用。",
                        help="用于构建 KV Cache 状态的 prompt")
    parser.add_argument("--num_blocks", type=int, default=NUM_BLOCKS)
    parser.add_argument("--warmup_decode", type=int, default=5,
                        help="正式 profile 前先跑多少步 decode 热身（默认 5）")
    parser.add_argument("--profile_steps", type=int, default=3,
                        help="对多少步 decode 做 profile（默认 3，结果取平均）")
    parser.add_argument("--top_k", type=int, default=30, help="每类输出 Top-K 条")
    parser.add_argument("--fuse_decode", action="store_true")
    parser.add_argument("--flash_prefill", action="store_true")
    parser.add_argument("--compile_ffn", action="store_true")
    parser.add_argument("--quantization", default=None,
                        choices=["fp16", "int8", "int4", "gptq", "awq"])
    parser.add_argument("--record_shapes", action="store_true")
    parser.add_argument("--no_trace", action="store_true", help="不导出 Chrome trace")
    parser.add_argument("--output_dir", default=None, help="结果保存目录（默认打印到终端）")
    return parser.parse_args()


# ──────────────────────────── Prefill ────────────────────────────

@torch.no_grad()
def do_prefill(tokenizer, model, ctx, prompt: str, apply_chat_template=True):
    """执行 prefill，返回 (next_tokens, prompt_len)"""
    if apply_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attn_mask = enc["attention_mask"].to(DEVICE)
    prompt_len = input_ids.shape[1]

    ctx.reset_for_batch(1)
    ctx.prompt_lens = [prompt_len]
    ctx.seq_states[0].ensure_blocks_for(prompt_len)

    ctx.is_prefill = True
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits
    ctx.seq_states[0].seq_len = prompt_len
    ctx.is_prefill = False

    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_token, prompt_len


# ──────────────────────────── Decode step ────────────────────────────

@torch.no_grad()
def decode_step(model, ctx, next_tokens):
    """执行一步 decode，返回下一个 token"""
    ctx.seq_states[0].ensure_blocks_for(ctx.seq_states[0].seq_len + 1)
    ctx.decode_block_table, ctx.decode_seq_lens, pos_ids = _build_decode_metadata(ctx)
    out = model(input_ids=next_tokens, position_ids=pos_ids, use_cache=False)
    ctx.seq_states[0].seq_len += 1
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_token


# ──────────────────────────── Profiler helpers ────────────────────────────

def _device_time_us(evt, attr):
    v = getattr(evt, attr, None)
    if v is not None:
        return float(v)
    legacy = getattr(evt, attr.replace("device_", "cuda_"), None)
    return float(legacy) if legacy is not None else 0.0


def _collect_torch_ops(prof, top_k):
    rows = {}
    for evt in prof.key_averages():
        if not evt.key.startswith(("aten::", "prim::")):
            continue
        name = evt.key
        if name not in rows:
            rows[name] = {
                "name": name,
                "calls": 0,
                "cpu_total_ms": 0.0,
                "self_cpu_ms": 0.0,
                "device_total_ms": 0.0,
                "self_device_ms": 0.0,
            }
        r = rows[name]
        r["calls"] += int(getattr(evt, "count", 0))
        r["cpu_total_ms"] += float(getattr(evt, "cpu_time_total", 0)) / 1000.0
        r["self_cpu_ms"] += float(getattr(evt, "self_cpu_time_total", 0)) / 1000.0
        r["device_total_ms"] += _device_time_us(evt, "device_time_total") / 1000.0
        r["self_device_ms"] += _device_time_us(evt, "self_device_time_total") / 1000.0

    result = sorted(rows.values(), key=lambda x: x["device_total_ms"], reverse=True)
    for r in result:
        for k in ("cpu_total_ms", "self_cpu_ms", "device_total_ms", "self_device_ms"):
            r[k] = round(r[k], 3)
    return result[:top_k]


def _collect_cuda_kernels(prof, top_k):
    grouped = defaultdict(lambda: {"name": "", "calls": 0, "device_total_ms": 0.0})
    for evt in prof.events():
        if str(getattr(evt, "device_type", "")) != "DeviceType.CUDA":
            continue
        grouped[evt.name]["name"] = evt.name
        grouped[evt.name]["calls"] += 1
        grouped[evt.name]["device_total_ms"] += _device_time_us(evt, "device_time_total") / 1000.0

    result = sorted(grouped.values(), key=lambda x: x["device_total_ms"], reverse=True)
    for r in result:
        r["device_total_ms"] = round(r["device_total_ms"], 3)
    return result[:top_k]


# ──────────────────────────── Table formatter ────────────────────────────

def _fmt_table(rows, columns):
    if not rows:
        return "  (empty)"
    widths = {k: len(title) for k, title in columns}
    for row in rows:
        for k, _ in columns:
            widths[k] = max(widths[k], len(str(row.get(k, ""))))
    sep = "  " + "  ".join("-" * widths[k] for k, _ in columns)
    header = "  " + "  ".join(t.ljust(widths[k]) for k, t in columns)
    lines = [header, sep]
    for row in rows:
        lines.append("  " + "  ".join(str(row.get(k, "")).ljust(widths[k]) for k, _ in columns))
    return "\n".join(lines)


# ──────────────────────────── Main ────────────────────────────

def main():
    args = parse_args()

    route = detect_model_route(args.model_path)
    if route.backend != "hf":
        raise ValueError(f"仅支持 HF 路径，检测到 backend={route.backend}")
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA")

    print(f"[INFO] 加载模型: {args.model_path}")
    tokenizer, model = load_model(args.model_path, quantization=args.quantization)
    ctx = build_paged_context(model, num_blocks=args.num_blocks)
    install_paged_attention(model, ctx, fuse_kv=args.fuse_decode, flash_prefill=args.flash_prefill)
    install_fused_decode_ops(model, ctx, enabled=args.fuse_decode)
    install_torch_compile_ffn(model, ctx=ctx, enabled=args.compile_ffn, decode_only=True)

    # ── Prefill ──
    print(f"[INFO] Prefill: \"{args.prompt[:60]}\"")
    torch.cuda.synchronize()
    next_tokens, prompt_len = do_prefill(tokenizer, model, ctx, args.prompt)
    torch.cuda.synchronize()
    print(f"[INFO] Prefill 完成，prompt_len={prompt_len}")

    # ── Decode 热身 ──
    print(f"[INFO] Decode 热身: {args.warmup_decode} 步")
    for _ in range(args.warmup_decode):
        next_tokens = decode_step(model, ctx, next_tokens)
    torch.cuda.synchronize()

    # ── Profile decode steps ──
    print(f"[INFO] 开始 profiling decode: {args.profile_steps} 步")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=args.record_shapes,
        profile_memory=False,
        with_stack=False,
        acc_events=True,
    ) as prof:
        for step_i in range(args.profile_steps):
            with record_function(f"decode_step_{step_i}"):
                next_tokens = decode_step(model, ctx, next_tokens)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    avg_step_ms = elapsed_ms / args.profile_steps
    print(f"[INFO] Profile 完成，{args.profile_steps} 步共 {elapsed_ms:.2f} ms，"
          f"平均每步 {avg_step_ms:.2f} ms")

    # ── 收集结果 ──
    torch_ops = _collect_torch_ops(prof, args.top_k)
    cuda_kernels = _collect_cuda_kernels(prof, args.top_k)

    # ── 打印 ──
    torch_cols = [
        ("name", "operator"),
        ("calls", "calls"),
        ("device_total_ms", "device_total_ms"),
        ("self_device_ms", "self_device_ms"),
        ("cpu_total_ms", "cpu_total_ms"),
        ("self_cpu_ms", "self_cpu_ms"),
    ]
    kernel_cols = [
        ("name", "cuda_kernel"),
        ("calls", "calls"),
        ("device_total_ms", "device_total_ms"),
    ]

    print(f"\n{'='*70}")
    print(f" Decode 阶段算子耗时（{args.profile_steps} 步累计，按 device_total_ms 排序）")
    print(f" prompt_len={prompt_len}  warmup_decode={args.warmup_decode}  avg_step={avg_step_ms:.2f} ms")
    print(f"{'='*70}")

    print("\n[Torch/ATen 算子 Top-{top_k}]".format(top_k=args.top_k))
    print(_fmt_table(torch_ops, torch_cols))

    print(f"\n[CUDA Kernel Top-{args.top_k}]")
    print(_fmt_table(cuda_kernels, kernel_cols))

    # ── 保存 ──
    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "prompt_len": prompt_len,
            "warmup_decode_steps": args.warmup_decode,
            "profile_steps": args.profile_steps,
            "total_profile_ms": round(elapsed_ms, 3),
            "avg_step_ms": round(avg_step_ms, 3),
            "torch_ops": torch_ops,
            "cuda_kernels": cuda_kernels,
        }
        json_path = out_dir / "decode_profile.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] JSON 已保存: {json_path}")

        if not args.no_trace:
            trace_path = out_dir / "decode_chrome_trace.json"
            prof.export_chrome_trace(str(trace_path))
            print(f"[INFO] Chrome trace 已保存: {trace_path}")


if __name__ == "__main__":
    main()
