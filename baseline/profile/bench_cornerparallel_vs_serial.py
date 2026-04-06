#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_cornerparallel_vs_serial.py
===================================
对比两种调度策略的端到端性能，工作负载固定：
  - 每条 request：prefill = 1000 token，decode = 5 token

对角流水稳态示意（step t）：
  req t   → prefill  (1000 token)
  req t-1 → decode step 1
  req t-2 → decode step 2
  req t-3 → decode step 3
  req t-4 → decode step 4
  ────────────────────────────
  共 1 prefill + 4 decode，合并为一次前向传播

A) Serial：prefill → decode 严格串行，两次独立前向
B) Corner：CornerParallel 对角流水，prefill_chunk=1000，window_k=5（decode stage 1..4）

用法：
  cd /root/code/sii_project/baseline
  python profile/bench_cornerparallel_vs_serial.py --model_path $MODEL_PATH
  python profile/bench_cornerparallel_vs_serial.py --model_path $MODEL_PATH --num_requests 32
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_utils import load_model
from dynamic_batching import DynamicBatchEngine

# ── 固定工作负载配置 ──────────────────────────────────────────
TARGET_PREFILL_TOKENS = 1000   # 每条 request 的 prefill 长度
TARGET_DECODE_TOKENS  = 20     # 每条 request 的 decode 长度（max_new_tokens）
WINDOW_K              = 5      # cornerparallel_window_k：选 decode stage 1..4（K-1=4 条 decode）


# ─────────────────────────────────────────────────────────────
# 生成固定长度 prompt
# ─────────────────────────────────────────────────────────────

def make_fixed_prompts(model_path: str, num_requests: int, target_tokens: int) -> list[str]:
    """
    加载 tokenizer，构造 num_requests 条 token 数恰好为 target_tokens 的 prompt。
    用一段固定中文文本循环填充，再截断到精确 token 数后 decode 回字符串。
    """
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    base_text = (
        "大语言模型（Large Language Model，LLM）是基于Transformer架构的深度学习模型，"
        "通过在海量文本数据上进行预训练，学习语言的统计规律和语义知识。"
        "推理阶段分为Prefill和Decode两个阶段：Prefill阶段将输入token并行编码并写入KV Cache；"
        "Decode阶段自回归地逐token生成，每步只处理一个新token。"
        "Paged Attention技术将KV Cache分块管理，使不同序列可以共享物理内存块，"
        "显著提高内存利用率。动态批处理允许不同请求在同一步骤内并行执行，"
        "进一步提升GPU的吞吐量。CornerParallel调度在对角流水线中将新请求的prefill"
        "与已有请求的decode合并为一次前向传播，实现计算与访存的重叠。"
    )

    # 重复直到字符数充足
    repeated = base_text * ((target_tokens * 6 // len(base_text)) + 2)
    base_ids  = tokenizer.encode(repeated, add_special_tokens=False)

    prompts = []
    for i in range(num_requests):
        # 每条 prompt 从不同偏移截取，避免完全重复
        offset = (i * 37) % max(1, len(base_ids) - target_tokens)
        chunk  = base_ids[offset : offset + target_tokens]
        if len(chunk) < target_tokens:
            chunk = (base_ids * 2)[offset : offset + target_tokens]
        text   = tokenizer.decode(chunk, skip_special_tokens=True)
        prompts.append(text)

    # 验证实际 token 数
    sample_len = len(tokenizer.encode(prompts[0], add_special_tokens=False))
    print(f"[INFO] 生成 {num_requests} 条 prompt，每条约 {sample_len} token（目标 {target_tokens}）")
    return prompts


# ─────────────────────────────────────────────────────────────
# A / B 引擎
# ─────────────────────────────────────────────────────────────

def run_serial(model_path: str, prompts: list[str], args) -> dict:
    """A: batch=1，每条 request 独立 prefill → decode，完全串行。"""
    print("\n" + "=" * 64)
    print("[A] Serial: batch=1，prefill(1000) → decode(5)，逐条串行")
    print("=" * 64)
    engine = DynamicBatchEngine(
        model_path=model_path,
        max_batch_size=1,                    # 每次只处理一条 request
        max_batch_prefill_tokens=TARGET_PREFILL_TOKENS,
        max_new_tokens=TARGET_DECODE_TOKENS,
        num_blocks=args.num_blocks,
        enable_stream=False,
        token_cache_size=args.num_requests + 64,
        enable_mixed_prefill_decode=False,   # 不混合，严格串行
        prefill_chunk_size=0,                # 全量 prefill，不分块
        print_request_metrics=True,
        enable_cornerparallel_pipeline=False,
    )
    _, summary = engine.run_prompts(prompts)
    return summary


def run_cornerparallel(model_path: str, prompts: list[str], args) -> dict:
    """B: CornerParallel 对角流水，1 prefill + 4 decode 合并前向。"""
    print("\n" + "=" * 64)
    print(f"[B] CornerParallel: prefill_chunk={TARGET_PREFILL_TOKENS}, "
          f"window_k={WINDOW_K}  (decode stage 1..{WINDOW_K - 1})")
    print("=" * 64)
    engine = DynamicBatchEngine(
        model_path=model_path,
        max_batch_size=args.max_batch_size,
        max_batch_prefill_tokens=TARGET_PREFILL_TOKENS * args.max_batch_size,
        max_new_tokens=TARGET_DECODE_TOKENS,
        num_blocks=args.num_blocks,
        enable_stream=False,
        token_cache_size=args.num_requests + 64,
        enable_mixed_prefill_decode=True,    # prefill + decode 合并为一次前向
        prefill_chunk_size=TARGET_PREFILL_TOKENS,
        print_request_metrics=True,
        enable_cornerparallel_pipeline=True,
        cornerparallel_window_k=WINDOW_K,    # stage 1..4 → 最多 4 条 decode
        cornerparallel_prefill_per_step=1,
    )
    _, summary = engine.run_prompts(prompts)
    return summary


# ─────────────────────────────────────────────────────────────
# 结果打印
# ─────────────────────────────────────────────────────────────

def print_comparison(serial_s: dict, corner_s: dict):
    METRICS = [
        ("overall_throughput_tps",  "整体吞吐量 (token/s)",        True),
        ("wall_time_sec",           "总耗时 (s)",                   False),
        ("avg_latency_ms",          "平均端到端延迟 (ms)",          False),
        ("p50_latency_ms",          "P50 延迟 (ms)",                False),
        ("p95_latency_ms",          "P95 延迟 (ms)",                False),
        ("avg_ttft_ms",             "平均 TTFT (ms)",               False),
        ("p95_ttft_ms",             "P95 TTFT (ms)",                False),
        ("avg_service_latency_ms",  "平均 service 延迟 (ms)",       False),
        ("p95_service_latency_ms",  "P95 service 延迟 (ms)",        False),
        ("avg_service_ttft_ms",     "平均 service TTFT (ms)",       False),
        ("overall_prefill_tps",     "整体 prefill tps",             True),
        ("overall_decode_tps",      "整体 decode tps",              True),
        ("peak_gpu_mem_gb",         "峰值 GPU 显存 (GB)",            False),
    ]

    print("\n" + "=" * 82)
    print(f" CornerParallel vs Serial  "
          f"[prefill={TARGET_PREFILL_TOKENS} tok, decode={TARGET_DECODE_TOKENS} tok]")
    print("=" * 82)
    hdr = f"  {'指标':<32}  {'Serial (A)':>14}  {'Corner (B)':>14}  {'提升':>8}"
    print(hdr)
    print("  " + "-" * 76)

    for key, label, higher_better in METRICS:
        a = serial_s.get(key)
        b = corner_s.get(key)
        if a is None or b is None:
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != 0:
            pct = ((b - a) / a * 100) if higher_better else ((a - b) / a * 100)
            sign = "+" if pct >= 0 else ""
            pct_str = f"{sign}{pct:.1f}%"
        else:
            pct_str = "N/A"
        print(f"  {label:<32}  {str(a):>14}  {str(b):>14}  {pct_str:>8}")

    print("=" * 82)
    print()
    print("[Corner Parallel 参数]")
    print(f"  prefill_chunk_size        = {TARGET_PREFILL_TOKENS}")
    print(f"  cornerparallel_window_k   = {WINDOW_K}  (decode stage 1..{WINDOW_K-1}，每步最多 {WINDOW_K-1} 条 decode)")
    print(f"  enable_mixed_prefill_decode = True  (prefill+decode 合并单次前向)")
    print(f"  max_new_tokens            = {TARGET_DECODE_TOKENS}")


# ─────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="CornerParallel vs Serial 对比"
    )
    parser.add_argument("--model_path",    required=True, help="模型本地路径")
    parser.add_argument("--num_requests",  type=int, default=20, help="合成 prompt 数量")
    parser.add_argument("--max_batch_size",type=int, default=8,  help="CornerParallel 最大 batch 大小（Serial 固定为 1）")
    parser.add_argument("--decode_tokens", type=int, default=None, help="覆盖 TARGET_DECODE_TOKENS")
    parser.add_argument("--window_k",      type=int, default=None, help="覆盖 WINDOW_K（decode 并发数 = window_k-1）")
    parser.add_argument("--num_blocks",    type=int, default=4096)
    parser.add_argument("--output", default="bench_cornerparallel_vs_serial.json")
    return parser.parse_args()


def main():
    global TARGET_DECODE_TOKENS, WINDOW_K

    args = parse_args()
    if args.decode_tokens is not None:
        TARGET_DECODE_TOKENS = args.decode_tokens
    if args.window_k is not None:
        WINDOW_K = args.window_k

    print(f"\n工作负载：prefill={TARGET_PREFILL_TOKENS} token/req，"
          f"decode={TARGET_DECODE_TOKENS} token/req，"
          f"共 {args.num_requests} 条 request")
    print(f"Serial:  batch=1（逐条串行）")
    print(f"Corner:  batch={args.max_batch_size}，window_k={WINDOW_K}（最多 {WINDOW_K-1} 条 decode 并行）")

    prompts = make_fixed_prompts(args.model_path, args.num_requests, TARGET_PREFILL_TOKENS)

    serial_summary = run_serial(args.model_path, prompts, args)
    corner_summary = run_cornerparallel(args.model_path, prompts, args)

    print_comparison(serial_summary, corner_summary)

    payload = {
        "serial": serial_summary,
        "corner": corner_summary,
        "config": {
            "model_path":           args.model_path,
            "num_requests":         args.num_requests,
            "target_prefill_tokens": TARGET_PREFILL_TOKENS,
            "target_decode_tokens": TARGET_DECODE_TOKENS,
            "corner_window_k":      WINDOW_K,
            "max_batch_size":       args.max_batch_size,
        },
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
