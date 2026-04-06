#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark.py
============
吞吐量 & 延迟基准测试脚本

使用方式：
  # 运行基准测试
  python benchmark.py --model_path /path/to/model --output results_baseline.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from _bootstrap import setup_path

setup_path()

from baseline.attention import install_paged_attention
from baseline.backend_router import detect_model_route
from baseline.config import DEVICE, MAX_NEW_TOKENS, NUM_BLOCKS
from baseline.gguf_backend import GGUFBackend
from baseline.inference import infer_single
from baseline.model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    install_torch_compile_ffn,
    load_model,
)
from baseline.token_cache import HFTokenCache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_FILE = PROJECT_ROOT / "data" / "prompts" / "prompts.jsonl"


def load_prompts(prompt_file: str) -> list:
    """读取 prompts.jsonl，每行格式：{"id": 1, "prompt": "..."}"""
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    print(f"[INFO] 已加载 {len(prompts)} 条 prompt（来自 {prompt_file}）")
    return prompts


def run_benchmark(
    tokenizer,
    model,
    ctx,
    prompts: list,
    *,
    token_cache: HFTokenCache | None = None,
    use_chat_template: bool = False,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    print(f"\n[Benchmark] 共 {len(prompts)} 条 prompt，开始推理...")
    print("-" * 68)

    token_cache = token_cache or HFTokenCache(tokenizer)
    latencies = []
    ttfts = []
    prefill_ms = []
    decode_ms = []
    total_out = 0
    total_in = 0
    total_decode_tokens = 0

    torch.cuda.reset_peak_memory_stats(DEVICE)
    t_wall_start = time.perf_counter()

    for i, item in enumerate(prompts):
        prompt = item["prompt"] if isinstance(item, dict) else item
        res = infer_single(
            tokenizer,
            model,
            prompt,
            ctx,
            stream_output=False,
            apply_chat_template=use_chat_template,
            return_output_text=False,
            token_cache=token_cache,
            max_new_tokens=max_new_tokens,
        )

        latencies.append(res["total_latency_ms"])
        ttfts.append(res["ttft_ms"])
        prefill_ms.append(res["prefill_latency_ms"])
        decode_ms.append(res["decode_latency_ms"])
        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        total_decode_tokens += res["decode_tokens"]

        print(
            f"  [{i+1:3d}/{len(prompts)}]  "
            f"latency={res['total_latency_ms']:8.1f} ms  "
            f"ttft={res['ttft_ms']:8.1f} ms  "
            f"prefill={res['prefill_tps']:6.1f} token/s  "
            f"decode={res['decode_tps']:6.1f} token/s  "
            f"throughput={res['throughput_tps']:6.1f} token/s  "
            f"output={res['output_tokens']:4d} tokens"
        )

    wall_time = time.perf_counter() - t_wall_start
    stats = {
        "total_prompts": len(prompts),
        "total_output_tokens": total_out,
        "wall_time_sec": round(wall_time, 2),
        "max_new_tokens_cfg": max_new_tokens,
        "overall_throughput_tps": round(total_out / wall_time, 2) if wall_time > 0 else 0.0,
        "overall_prefill_tps": round(total_in / (sum(prefill_ms) / 1000), 2) if sum(prefill_ms) > 0 else 0.0,
        "overall_decode_tps": round(
            total_decode_tokens / (sum(decode_ms) / 1000), 2
        ) if sum(decode_ms) > 0 and total_decode_tokens > 0 else 0.0,
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2),
        "avg_ttft_ms": round(float(np.mean(ttfts)), 2),
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 3),
    }
    stats.update(token_cache.stats())
    return stats


def run_benchmark_backend(
    backend: GGUFBackend,
    prompts: list,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    print(f"\n[Benchmark] 共 {len(prompts)} 条 prompt，开始推理...")
    print("-" * 68)

    latencies = []
    ttfts = []
    prefill_ms = []
    decode_ms = []
    total_out = 0
    total_in = 0
    total_decode_tokens = 0

    t_wall_start = time.perf_counter()

    for i, item in enumerate(prompts):
        prompt = item["prompt"] if isinstance(item, dict) else item
        res = backend.infer_single(prompt, max_new_tokens=max_new_tokens)

        latencies.append(res["total_latency_ms"])
        ttfts.append(res["ttft_ms"])
        prefill_ms.append(res["prefill_latency_ms"])
        decode_ms.append(res["decode_latency_ms"])
        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        total_decode_tokens += res["decode_tokens"]

        print(
            f"  [{i+1:3d}/{len(prompts)}]  "
            f"latency={res['total_latency_ms']:8.1f} ms  "
            f"ttft={res['ttft_ms']:8.1f} ms  "
            f"prefill={res['prefill_tps']:6.1f} token/s  "
            f"decode={res['decode_tps']:6.1f} token/s  "
            f"throughput={res['throughput_tps']:6.1f} token/s  "
            f"output={res['output_tokens']:4d} tokens"
        )

    wall_time = time.perf_counter() - t_wall_start
    stats = {
        "total_prompts": len(prompts),
        "total_output_tokens": total_out,
        "wall_time_sec": round(wall_time, 2),
        "max_new_tokens_cfg": max_new_tokens,
        "overall_throughput_tps": round(total_out / wall_time, 2) if wall_time > 0 else 0.0,
        "overall_prefill_tps": round(total_in / (sum(prefill_ms) / 1000), 2) if sum(prefill_ms) > 0 else 0.0,
        "overall_decode_tps": round(
            total_decode_tokens / (sum(decode_ms) / 1000), 2
        ) if sum(decode_ms) > 0 and total_decode_tokens > 0 else 0.0,
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 2) if latencies else 0.0,
        "avg_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
        "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
        "peak_gpu_mem_gb": backend.peak_gpu_mem_gb(),
        "backend": backend.backend,
        "model_format": backend.model_format,
    }
    stats.update(backend.token_cache_stats())
    return stats


def print_stats(stats: dict):
    """格式化打印 benchmark 结果"""
    labels = {
        "backend": "推理后端                  ",
        "model_format": "模型格式                  ",
        "total_prompts": "测试 prompt 数",
        "total_output_tokens": "总输出 tokens",
        "wall_time_sec": "总耗时 (sec)",
        "max_new_tokens_cfg": "max_new_tokens 配置",
        "overall_throughput_tps": "整体吞吐率 (tokens/sec)  ",
        "overall_prefill_tps": "Prefill 吞吐率 (tokens/sec)",
        "overall_decode_tps": "Decode 吞吐率 (tokens/sec) ",
        "avg_latency_ms": "平均延迟 (ms)            ",
        "p50_latency_ms": "P50 延迟 (ms)            ",
        "p95_latency_ms": "P95 延迟 (ms)            ",
        "p99_latency_ms": "P99 延迟 (ms)            ",
        "avg_ttft_ms": "平均 TTFT (ms)            ",
        "p95_ttft_ms": "P95 TTFT (ms)             ",
        "peak_gpu_mem_gb": "峰值显存 (GB)             ",
        "token_cache_hits": "Token缓存命中             ",
        "token_cache_misses": "Token缓存未命中           ",
        "token_cache_hit_rate": "Token缓存命中率           ",
    }
    print("\n" + "=" * 68)
    print(" Benchmark 结果汇总（baseline）")
    print("=" * 68)
    for key, label in labels.items():
        val = stats.get(key, "N/A")
        print(f"  {label:<40s}: {val}")
    print("=" * 68)
    print("  注：精度指标请运行 evaluate_accuracy.py")
    print("=" * 68)


def parse_args():
    parser = argparse.ArgumentParser(description="LLM 推理吞吐 & 延迟基准测试")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="模型本地路径，例如 /data/models/Qwen2.5-7B-Instruct",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
        help="prompt 文件路径（默认：prompts.jsonl）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="结果保存路径（JSON），例如 results_baseline.json",
    )
    parser.add_argument(
        "--num_blocks",
        type=int,
        default=NUM_BLOCKS,
        help="Paged KV 物理块总数",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["fp16", "int8", "int4", "gptq", "awq"],
        help="量化方式：fp16（默认）/ int8 / int4 / gptq / awq",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="最大生成 token 数",
    )
    parser.add_argument(
        "--token_cache_size",
        type=int,
        default=2048,
        help="Token 缓存最大条目数",
    )
    parser.add_argument(
        "--compile_ffn",
        action="store_true",
        help="启用 torch.compile 编译每层 FFN/MLP（默认关闭）",
    )
    parser.add_argument(
        "--fuse_decode",
        action="store_true",
        help="启用 decode 阶段算子融合：Fused SwiGLU + Fused KV proj（默认关闭）",
    )
    parser.add_argument(
        "--flash_prefill",
        action="store_true",
        help="启用 Triton Flash Attention 替换 prefill 阶段的 F.scaled_dot_product_attention（默认关闭）",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help="对 HF Instruct 模型启用 chat template；默认关闭以和基线 benchmark 对齐",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    route = detect_model_route(args.model_path)
    backend = None

    prompts = load_prompts(args.prompt_file)

    if route.backend == "hf":
        tokenizer, model = load_model(args.model_path, quantization=args.quantization)
        token_cache = HFTokenCache(tokenizer, max_entries=args.token_cache_size)
        ctx = build_paged_context(model, num_blocks=args.num_blocks)
        install_paged_attention(
            model,
            ctx,
            fuse_kv=args.fuse_decode,
            flash_prefill=args.flash_prefill,
        )
        install_fused_decode_ops(model, ctx, enabled=args.fuse_decode)
        install_torch_compile_ffn(
            model,
            ctx=ctx,
            enabled=args.compile_ffn,
            decode_only=True,
        )
        stats = run_benchmark(
            tokenizer,
            model,
            ctx,
            prompts,
            token_cache=token_cache,
            use_chat_template=args.use_chat_template,
            max_new_tokens=args.max_new_tokens,
        )
        stats["backend"] = "hf"
        stats["model_format"] = route.model_format
    else:
        backend = GGUFBackend(args.model_path, token_cache_size=args.token_cache_size)
        stats = run_benchmark_backend(
            backend,
            prompts,
            max_new_tokens=args.max_new_tokens,
        )

    print_stats(stats)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] 结果已保存至: {args.output}")

    if backend is not None:
        backend.close()
