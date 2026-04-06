#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
baseline_inference.py  ——  Paged Attention 版本（支持多 batch）
================================================================
自实现 Paged Attention，不依赖 vLLM 后端，使用 Triton 加速 decode 阶段。

模块结构
────────
  config.py          全局超参
  kv_cache.py        BlockAllocator / KVCachePool / SequenceState
  triton_kernel.py   Triton kernel + paged_attn_decode
  attention.py       PagedAttentionContext + install_paged_attention
  model_utils.py     load_model + build_paged_context
  inference.py       infer_batch + infer_single
  baseline_inference.py  CLI 入口（本文件）

快速运行
────────
  # 单条
  python baseline_inference.py --model_path /path/to/model

  # 多条（batch）
  python baseline_inference.py --model_path /path/to/model \\
      --prompts "问题1" "问题2" "问题3"
"""

import argparse
import json
from pathlib import Path

import torch

from _bootstrap import setup_path

setup_path()

from baseline.attention import install_paged_attention
from baseline.backend_router import detect_model_route
from baseline.config import MAX_NEW_TOKENS, NUM_BLOCKS
from baseline.gguf_backend import GGUFBackend
from baseline.inference import infer_batch
from baseline.model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    install_torch_compile_ffn,
    load_model,
)
from baseline.token_cache import HFTokenCache

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT_FILE = PROJECT_ROOT / "data" / "prompts" / "prompts_small5.jsonl"


def load_prompts(prompt_file: str) -> list[str]:
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompts.append(item["prompt"] if isinstance(item, dict) else item)
    return prompts


def parse_args():
    parser = argparse.ArgumentParser(description="LLM Paged Attention 推理基准（支持多 batch）")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=["请用三句话解释大语言模型推理中KV Cache的作用。"],
        help="一条或多条 prompt（多条时自动 batch 推理）",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=None,
        help=f"从 jsonl 文件读取 prompt，设置后优先于 --prompts（默认示例：{DEFAULT_PROMPT_FILE.name}）",
    )
    parser.add_argument("--num_blocks", type=int, default=NUM_BLOCKS)
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        choices=["fp16", "int8", "int4", "gptq", "awq"],
        help="量化方式：fp16（默认）/ int8 / int4 / gptq / awq",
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
        "--token_cache_size",
        type=int,
        default=2048,
        help="Token 缓存最大条目数",
    )
    parser.add_argument(
        "--kv_compress", action="store_true",
        help="启用 KV cache 压缩（StreamingLLM+H2O，适合长序列）"
    )
    parser.add_argument("--kv_max_len",    type=int, default=512,
                        help="触发 KV 压缩的序列长度阈值（默认 512）")
    parser.add_argument("--kv_budget",     type=int, default=256,
                        help="压缩后保留的 token 数（默认 256）")
    parser.add_argument("--kv_sink_size",  type=int, default=4,
                        help="Attention sink token 数（默认 4）")
    parser.add_argument("--kv_recent_size",type=int, default=32,
                        help="始终保留的末尾 token 数（默认 32）")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    route = detect_model_route(args.model_path)
    backend = None

    prompts = load_prompts(args.prompt_file) if args.prompt_file else args.prompts
    print(f"\n[推理] batch_size={len(prompts)}")
    for i, prompt in enumerate(prompts):
        print(f"  [seq{i}] {prompt}")

    if route.backend == "hf":
        tokenizer, model = load_model(args.model_path, quantization=args.quantization)
        token_cache = HFTokenCache(tokenizer, max_entries=args.token_cache_size)
        ctx = build_paged_context(
            model,
            num_blocks=args.num_blocks,
            kv_compress_enable=args.kv_compress,
            kv_max_len=args.kv_max_len,
            kv_budget=args.kv_budget,
            kv_sink_size=args.kv_sink_size,
            kv_recent_size=args.kv_recent_size,
        )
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
        results = infer_batch(
            tokenizer,
            model,
            prompts,
            ctx,
            stream_output=True,
            apply_chat_template=True,
            token_cache=token_cache,
        )
        for item in results:
            item["backend"] = "hf"
            item["model_format"] = route.model_format
        cache_stats = token_cache.stats()
        peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        free_blocks = ctx.kv_pool.data.shape[1] - sum(len(s.block_table) for s in ctx.seq_states)
        backend_label = "Paged Attention"
    else:
        backend = GGUFBackend(args.model_path, token_cache_size=args.token_cache_size)
        results = backend.infer_batch(
            prompts,
            enable_stream=True,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        cache_stats = backend.token_cache_stats()
        peak_gpu_mem_gb = backend.peak_gpu_mem_gb()
        free_blocks = None
        backend_label = "GGUF / llama.cpp"

    print("\n" + "=" * 64)
    print(f" 推理结果（{backend_label} | batch={len(results)}）")
    print("=" * 64)
    for i, result in enumerate(results):
        print(f"\n  ── seq{i} ──")
        print(f"  输入   : {result['prompt']}")
        print(f"  输出   : {result['output']}")
        print(f"  输入 tokens   : {result['input_tokens']}")
        print(f"  输出 tokens   : {result['output_tokens']}")
        print(f"  总延迟         : {result['total_latency_ms']} ms")
        print(f"  TTFT          : {result['ttft_ms']} ms")
        print(f"  Prefill 吞吐   : {result['prefill_tps']} tokens/sec")
        print(f"  Decode 吞吐    : {result['decode_tps']} tokens/sec")
        print(f"  吞吐率         : {result['throughput_tps']} tokens/sec")
        print(f"  后端           : {result.get('backend', 'N/A')}")
        print(f"  模型格式       : {result.get('model_format', 'N/A')}")
    print("-" * 64)
    print(f"  峰值显存       : {peak_gpu_mem_gb}")
    print(f"  空闲物理块     : {free_blocks}")
    print(f"  Token缓存命中  : {cache_stats.get('token_cache_hits')}")
    print(f"  Token缓存未命中: {cache_stats.get('token_cache_misses')}")
    print(f"  Token缓存命中率: {cache_stats.get('token_cache_hit_rate')}")
    print("=" * 64)

    if backend is not None:
        backend.close()
