#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_decode_experiment.py
========================
系统性验证 decode 阶段三项优化的收益：

变量维度：
  - Config: Baseline / +PreallocMeta / +FusedRMSNorm / +Both
  - prompt_len: short(~16) / medium(~64) / long(~256)
  - decode_steps: 每条 prompt 生成的 token 数（固定 100）

指标：
  per_step_ms  —— 单步 decode wall-clock 均值（ms）
  std_ms       —— 标准差
  p50_ms       —— 中位数
  p95_ms       —— P95
  tps          —— tokens/s
  speedup      —— 相对 Baseline 的加速比

用法：
  cd /root/code/sii_project/profile
  python3 run_decode_experiment.py --model_path ../../../Qwen2.5-0.5B-Instruct/
"""
from __future__ import annotations

import argparse
import statistics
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
from inference import (
    _build_decode_metadata,
    _eos_token_ids,
    _init_preallocated_metadata,
    _refresh_block_table,
)
from model_utils import (
    build_paged_context,
    install_fused_rms_norm,
    load_model,
)

# ────────────────────── 测试用 prompt 集合 ──────────────────────

PROMPT_SETS = {
    "short(~16)": "你好，请介绍一下自己。",
    "medium(~64)": (
        "请详细解释大语言模型推理中KV Cache的作用，"
        "包括它如何减少重复计算、节省显存，以及在长序列推理中的重要性。"
    ),
    "long(~256)": (
        "请从以下几个维度详细分析Transformer架构：\n"
        "1. 自注意力机制（Self-Attention）的计算流程与复杂度；\n"
        "2. 多头注意力（Multi-Head Attention）相比单头的优势；\n"
        "3. 前馈网络（FFN）中SwiGLU激活函数的设计动机；\n"
        "4. RMSNorm相比LayerNorm的计算效率优势；\n"
        "5. Rotary Position Embedding（RoPE）的工作原理；\n"
        "6. KV Cache在decode阶段如何减少重复计算；\n"
        "7. Paged Attention如何解决KV Cache的显存碎片化问题；\n"
        "请结合Qwen2系列模型的具体参数进行说明。"
    ),
}


# ────────────────────── Prefill ──────────────────────

@torch.no_grad()
def do_prefill(tokenizer, model, ctx, prompt: str):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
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

    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return next_tok, prompt_len


# ────────────────────── Decode step ──────────────────────

@torch.no_grad()
def step_baseline(model, ctx, next_tokens):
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
    ctx.seq_states[0].ensure_blocks_for(ctx.seq_states[0].seq_len + 1)
    _refresh_block_table(ctx, 1, DEVICE)
    out = model(input_ids=next_tokens, position_ids=pos_ids, use_cache=False)
    ctx.seq_states[0].seq_len += 1
    ctx._preallocated_sl.add_(1)
    pos_ids.add_(1)
    return out.logits[:, -1, :].argmax(dim=-1, keepdim=True)


# ────────────────────── 核心 benchmark ──────────────────────

def _measure_steps(
    model, ctx, tokenizer, prompt: str,
    use_prealloc: bool,
    warmup: int, bench: int,
) -> dict:
    """
    1 次 prefill → warmup 步（不计时）→ bench 步（逐步计时）
    返回统计指标 dict。
    """
    next_tok, prompt_len = do_prefill(tokenizer, model, ctx, prompt)
    torch.cuda.synchronize()

    if use_prealloc:
        pos_ids = _init_preallocated_metadata(ctx, 1, DEVICE)
    else:
        ctx.decode_block_table = None
        ctx.decode_seq_lens = None
        pos_ids = None

    # warmup
    for _ in range(warmup):
        if use_prealloc:
            next_tok = step_prealloc(model, ctx, next_tok, pos_ids)
        else:
            next_tok = step_baseline(model, ctx, next_tok)
    torch.cuda.synchronize()

    # bench — 逐步计时
    step_ms = []
    for _ in range(bench):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if use_prealloc:
            next_tok = step_prealloc(model, ctx, next_tok, pos_ids)
        else:
            next_tok = step_baseline(model, ctx, next_tok)
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1000)

    avg  = statistics.mean(step_ms)
    std  = statistics.stdev(step_ms) if len(step_ms) > 1 else 0.0
    p50  = statistics.median(step_ms)
    p95  = sorted(step_ms)[int(len(step_ms) * 0.95)]
    return {
        "prompt_len": prompt_len,
        "avg_ms":  round(avg,  3),
        "std_ms":  round(std,  3),
        "p50_ms":  round(p50,  3),
        "p95_ms":  round(p95,  3),
        "tps":     round(1000.0 / avg, 2),
    }


# ────────────────────── 单组实验（一个 prompt_tag × config） ──────────────────────

def run_one(
    tokenizer, model, ctx, prompt: str,
    use_prealloc: bool,
    warmup: int, bench: int,
    n_repeat: int,             # 重复几轮取均值，提高稳定性
) -> dict:
    results = [
        _measure_steps(
            model, ctx, tokenizer, prompt,
            use_prealloc=use_prealloc,
            warmup=warmup, bench=bench,
        )
        for _ in range(n_repeat)
    ]
    # 取多轮平均
    avg_ms = statistics.mean(r["avg_ms"] for r in results)
    std_ms = statistics.mean(r["std_ms"] for r in results)
    p50_ms = statistics.mean(r["p50_ms"] for r in results)
    p95_ms = statistics.mean(r["p95_ms"] for r in results)
    tps    = statistics.mean(r["tps"]    for r in results)
    return {
        "prompt_len": results[0]["prompt_len"],
        "avg_ms": round(avg_ms, 3),
        "std_ms": round(std_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "tps":    round(tps,    2),
    }


# ────────────────────── 表格格式化 ──────────────────────

def _table(rows: list[dict], cols: list[tuple]) -> str:
    w = {k: len(h) for k, h in cols}
    for row in rows:
        for k, _ in cols:
            w[k] = max(w[k], len(str(row.get(k, ""))))
    sep    = "+-" + "-+-".join("-" * w[k] for k, _ in cols) + "-+"
    header = "| " + " | ".join(h.center(w[k]) for k, h in cols) + " |"
    lines  = [sep, header, sep]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k,"")).ljust(w[k]) for k,_ in cols) + " |")
    lines.append(sep)
    return "\n".join(lines)


# ────────────────────── CLI & 主流程 ──────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--warmup",   type=int, default=15,  help="每轮热身步数")
    p.add_argument("--bench",    type=int, default=100, help="每轮测速步数")
    p.add_argument("--n_repeat", type=int, default=3,   help="每组重复轮数取均值")
    return p.parse_args()


def main():
    args = parse_args()

    route = detect_model_route(args.model_path)
    assert route.backend == "hf" and torch.cuda.is_available()

    print(f"GPU   : {torch.cuda.get_device_name(0)}")
    print(f"Model : {args.model_path}")
    print(f"Config: warmup={args.warmup}  bench={args.bench}  repeat={args.n_repeat}")

    print("\n[INFO] 加载模型...")
    tokenizer, model = load_model(args.model_path)

    # ── 收集原始 norm 模块，后面可以用于还原 ──
    from attention import _get_transformer_layers
    layers = _get_transformer_layers(model)
    orig_norms = {}  # attr → {layer_idx: original_module}
    for attr in ("input_layernorm", "post_attention_layernorm"):
        orig_norms[attr] = {i: getattr(l, attr) for i, l in enumerate(layers)}
    inner = model.model if hasattr(model, "model") else model
    orig_norms["norm"] = getattr(inner, "norm")

    def restore_hf_norms():
        for attr in ("input_layernorm", "post_attention_layernorm"):
            for i, layer in enumerate(layers):
                setattr(layer, attr, orig_norms[attr][i])
        inner.norm = orig_norms["norm"]

    # ── 实验矩阵 ──
    CONFIGS = [
        # (label, use_prealloc, use_fuse_rms)
        ("Baseline",       False, False),
        ("+PreallocMeta",  True,  False),
        ("+FusedRMSNorm",  False, True),
        ("+Both",          True,  True),
    ]

    all_rows = []   # 用于最终大表
    prompt_tags = list(PROMPT_SETS.keys())

    for cfg_label, use_prealloc, use_fuse_rms in CONFIGS:
        print(f"\n{'='*60}")
        print(f"Config: {cfg_label}  (prealloc={use_prealloc}, fuse_rms={use_fuse_rms})")
        print('='*60)

        # 安装 / 还原 RMSNorm
        if use_fuse_rms:
            n = install_fused_rms_norm(model, enabled=True)
            print(f"  [INFO] FusedRMSNorm 已替换 {n} 个 norm")
        else:
            restore_hf_norms()
            print(f"  [INFO] HF 原始 RMSNorm 已还原")

        for tag in prompt_tags:
            prompt = PROMPT_SETS[tag]

            # 每次都重建 ctx，避免 KV cache 状态污染
            ctx = build_paged_context(model, num_blocks=NUM_BLOCKS)
            install_paged_attention(model, ctx, fuse_kv=False)

            print(f"  prompt_tag={tag} ...", end="", flush=True)
            stat = run_one(
                tokenizer, model, ctx, prompt,
                use_prealloc=use_prealloc,
                warmup=args.warmup,
                bench=args.bench,
                n_repeat=args.n_repeat,
            )
            stat["config"]     = cfg_label
            stat["prompt_tag"] = tag
            all_rows.append(stat)
            print(
                f" prompt_len={stat['prompt_len']:3d}"
                f"  avg={stat['avg_ms']:.3f}ms"
                f"  std={stat['std_ms']:.3f}"
                f"  p95={stat['p95_ms']:.3f}"
                f"  tps={stat['tps']:.1f}"
            )

    # ── 计算 speedup（相对同 prompt_tag 的 Baseline） ──
    baseline_avg = {}
    for r in all_rows:
        if r["config"] == "Baseline":
            baseline_avg[r["prompt_tag"]] = r["avg_ms"]

    for r in all_rows:
        base = baseline_avg[r["prompt_tag"]]
        r["speedup"] = f"{base / r['avg_ms']:.3f}x"
        r["saved_ms"] = f"{base - r['avg_ms']:.3f}"

    # ── 按 prompt_tag 分组打印 ──
    cols_main = [
        ("config",     "Config"),
        ("avg_ms",     "avg_ms"),
        ("std_ms",     "std_ms"),
        ("p50_ms",     "p50_ms"),
        ("p95_ms",     "p95_ms"),
        ("tps",        "tps"),
        ("speedup",    "speedup"),
        ("saved_ms",   "saved_ms"),
    ]

    print(f"\n\n{'#'*65}")
    print("  完整实验结果")
    print(f"{'#'*65}")
    print(f"  GPU   : {torch.cuda.get_device_name(0)}")
    print(f"  Model : {args.model_path.split('/')[-2] or args.model_path.split('/')[-1]}")
    print(f"  warmup={args.warmup}  bench={args.bench}  repeat={args.n_repeat}\n")

    for tag in prompt_tags:
        rows = [r for r in all_rows if r["prompt_tag"] == tag]
        plen = rows[0]["prompt_len"]
        print(f"\n── prompt_tag={tag}  (prompt_len={plen}) ──")
        print(_table(rows, cols_main))

    # ── 汇总表：各 config 在所有 prompt_len 的平均 speedup ──
    print(f"\n── 跨 prompt_len 平均加速比 ──")
    summary_rows = []
    for cfg_label, _, _ in CONFIGS:
        rows = [r for r in all_rows if r["config"] == cfg_label]
        avg_speedup = statistics.mean(
            float(r["speedup"].rstrip("x")) for r in rows
        )
        avg_tps = statistics.mean(r["tps"] for r in rows)
        avg_saved = statistics.mean(float(r["saved_ms"]) for r in rows)
        summary_rows.append({
            "config":     cfg_label,
            "avg_speedup": f"{avg_speedup:.3f}x",
            "avg_tps":     f"{avg_tps:.2f}",
            "avg_saved_ms": f"{avg_saved:.3f}",
        })
    sum_cols = [
        ("config",      "Config"),
        ("avg_speedup", "avg_speedup"),
        ("avg_tps",     "avg_tps (tok/s)"),
        ("avg_saved_ms","avg_saved_ms"),
    ]
    print(_table(summary_rows, sum_cols))


if __name__ == "__main__":
    main()
