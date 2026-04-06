#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

from _bootstrap import setup_path

setup_path()

from baseline.backend_router import detect_model_route
from baseline.dynamic_batching import DynamicBatchEngine
from baseline.gguf_dynamic_batching import GGUFDynamicBatchEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_FILE = PROJECT_ROOT / "data" / "prompts" / "prompts.jsonl"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "results" / "results_dynamic_batch.json"


def load_prompts(prompt_file: str):
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompts.append(item["prompt"] if isinstance(item, dict) else item)
    print(f"[INFO] 已加载 {len(prompts)} 条 prompt（来自 {prompt_file}）")
    return prompts


def parse_args():
    parser = argparse.ArgumentParser(description="动态 Batch 吞吐与延迟基准测试")
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
        help="prompt 文件路径（默认：prompts.jsonl）"
    )
    parser.add_argument("--max_new_tokens", type=int, default=64, help="最大生成 token 数")
    parser.add_argument("--max_batch_size", type=int, default=8, help="动态批处理最大 batch 大小")
    parser.add_argument(
        "--max_batch_prefill_tokens",
        type=int,
        default=4096,
        help="单轮准入的 prompt token 上限"
    )
    parser.add_argument("--num_blocks", type=int, default=4096, help="Paged KV 物理块总数")
    parser.add_argument("--token_cache_size", type=int, default=2048, help="Token 缓存最大条目数")
    parser.add_argument(
        "--prefill_chunk_size", type=int, default=0,
        help="Chunked prefill 每轮每请求最大 prefill token 数；0 表示关闭"
    )
    parser.add_argument(
        "--quantization", type=str, default=None,
        choices=["fp16", "int8", "int4", "gptq", "awq"],
        help="量化方式：fp16（默认）/ int8 / int4 / gptq / awq"
    )
    parser.add_argument(
        "--compile_ffn", action="store_true",
        help="启用 torch.compile 编译每层 FFN/MLP（默认关闭）"
    )
    parser.add_argument(
        "--disable_mixed_prefill_decode", action="store_true",
        help="关闭 decode+prefill 同轮合并（用于 A/B 对比）"
    )
    parser.add_argument(
        "--enable_cornerparallel_pipeline", action="store_true",
        help="启用 CornerParallel 严格对角流水调度（按 t-s 关系拼 prefill+decode）"
    )
    parser.add_argument(
        "--cornerparallel_window_k", type=int, default=0,
        help="CornerParallel 窗口大小 K；decode 仅尝试 stage=1..K-1"
    )
    parser.add_argument(
        "--cornerparallel_prefill_per_step", type=int, default=1,
        help="CornerParallel 每步推进的 prefill 请求数（默认 1）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_FILE),
        help="结果保存路径（JSON）"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prompts = load_prompts(args.prompt_file)
    route = detect_model_route(args.model_path)

    if route.backend == "hf":
        engine = DynamicBatchEngine(
            model_path=args.model_path,
            max_batch_size=args.max_batch_size,
            max_batch_prefill_tokens=args.max_batch_prefill_tokens,
            max_new_tokens=args.max_new_tokens,
            num_blocks=args.num_blocks,
            enable_stream=False,
            model_format=route.model_format,
            compile_ffn=args.compile_ffn,
            quantization=args.quantization,
            token_cache_size=args.token_cache_size,
            enable_mixed_prefill_decode=not args.disable_mixed_prefill_decode,
            prefill_chunk_size=args.prefill_chunk_size,
            enable_cornerparallel_pipeline=args.enable_cornerparallel_pipeline,
            cornerparallel_window_k=args.cornerparallel_window_k,
            cornerparallel_prefill_per_step=args.cornerparallel_prefill_per_step,
        )
    else:
        engine = GGUFDynamicBatchEngine(
            model_path=args.model_path,
            max_batch_size=args.max_batch_size,
            max_batch_prefill_tokens=args.max_batch_prefill_tokens,
            max_new_tokens=args.max_new_tokens,
            num_blocks=args.num_blocks,
            enable_stream=False,
            token_cache_size=args.token_cache_size,
        )
    results, summary = engine.run_prompts(prompts)

    print("\n" + "=" * 72)
    print(" 动态 Batch Benchmark 汇总")
    print("=" * 72)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("=" * 72)

    payload = {"summary": summary, "results": results}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 结果已保存至: {args.output}")

    close_fn = getattr(engine, "close", None)
    if callable(close_fn):
        close_fn()


if __name__ == "__main__":
    main()
