#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
profile_operators.py
====================
统计 baseline 推理链路中的算子使用次数与执行时间，重点覆盖：
  1. Torch / ATen 算子（来自 torch.profiler）
  2. 自定义 Triton 热路径（通过 record_function 打标签）
  3. CUDA kernel 启动明细（按 kernel name 聚合）

推荐用法：
  conda run -n vllmpy12 python profile_operators.py \
      --model_path /path/to/model \
      --prompt_file simple_prompt_tests/prompts_small5.jsonl \
      --run_name smoke_test \
      --max_new_tokens 16 \
      --warmup_prompts 1 \
      --profile_prompts 2
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent
BASELINE_DIR = PROFILE_DIR.parent / "baseline"
for path in (PROFILE_DIR, BASELINE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function


DEFAULT_PROMPT_FILE = BASELINE_DIR / "simple_prompt_tests" / "prompts_small5.jsonl"
DEFAULT_OUTPUT_ROOT = PROFILE_DIR / "profile_operator_runs"
CUSTOM_SCOPE_PREFIX = "custom_op::"
WORKLOAD_SCOPE_PREFIX = "workload::"


def _wrap_with_record_function(module, attr_name: str, scope_name: str) -> None:
    target = getattr(module, attr_name, None)
    if target is None or getattr(target, "__profile_wrapped__", False):
        return

    @functools.wraps(target)
    def wrapped(*args, **kwargs):
        with record_function(scope_name):
            return target(*args, **kwargs)

    wrapped.__profile_wrapped__ = True
    setattr(module, attr_name, wrapped)


def _install_profile_wrappers() -> None:
    import triton_kernel

    _wrap_with_record_function(triton_kernel, "paged_attn_decode", f"{CUSTOM_SCOPE_PREFIX}paged_attn_decode")
    _wrap_with_record_function(triton_kernel, "flash_attn_prefill", f"{CUSTOM_SCOPE_PREFIX}flash_attn_prefill")
    _wrap_with_record_function(triton_kernel, "dequantize_wna16", f"{CUSTOM_SCOPE_PREFIX}dequantize_wna16")
    _wrap_with_record_function(triton_kernel, "wna16_gemv", f"{CUSTOM_SCOPE_PREFIX}wna16_gemv")
    _wrap_with_record_function(triton_kernel, "swiglu_fused_gemv", f"{CUSTOM_SCOPE_PREFIX}swiglu_fused_gemv")
    _wrap_with_record_function(F, "scaled_dot_product_attention", f"{CUSTOM_SCOPE_PREFIX}scaled_dot_product_attention")


_install_profile_wrappers()

from attention import install_paged_attention
from backend_router import detect_model_route
from benchmark import load_prompts, print_stats, run_benchmark
from config import MAX_NEW_TOKENS, NUM_BLOCKS
from model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    install_torch_compile_ffn,
    load_model,
)
from token_cache import HFTokenCache


def parse_args():
    parser = argparse.ArgumentParser(description="统计 baseline 推理链路的算子使用量与执行时间")
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
        help="jsonl prompt 文件路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="单次 run 的输出目录；不传时自动写入 --output_root/--run_name",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help="profile_operators 的统一输出根目录",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="本次 run 的子目录名；不传时自动生成时间戳目录",
    )
    parser.add_argument(
        "--num_blocks",
        type=int,
        default=NUM_BLOCKS,
        help="Paged KV 物理块总数",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=min(MAX_NEW_TOKENS, 32),
        help="最大生成 token 数；本地 profiling 默认收敛到 32",
    )
    parser.add_argument(
        "--token_cache_size",
        type=int,
        default=2048,
        help="Token 缓存最大条目数",
    )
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
        help="启用 torch.compile 编译 decode 阶段 FFN",
    )
    parser.add_argument(
        "--fuse_decode",
        action="store_true",
        help="启用 decode 阶段算子融合",
    )
    parser.add_argument(
        "--flash_prefill",
        action="store_true",
        help="启用 Triton Flash Attention prefill",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help="对 HF instruct 模型启用 chat template",
    )
    parser.add_argument(
        "--warmup_prompts",
        type=int,
        default=1,
        help="profiling 前用于热身的 prompt 数量",
    )
    parser.add_argument(
        "--profile_prompts",
        type=int,
        default=2,
        help="实际纳入 profiling 的 prompt 数量；<=0 表示使用全部剩余 prompt",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=30,
        help="txt/json 中保留的 TopK 结果数",
    )
    parser.add_argument(
        "--sort_by",
        type=str,
        default="device_total_ms",
        choices=["device_total_ms", "self_device_ms", "cpu_total_ms", "calls"],
        help="排序字段",
    )
    parser.add_argument(
        "--record_shapes",
        action="store_true",
        help="记录输入 shape（会增加 profiler 开销）",
    )
    parser.add_argument(
        "--profile_memory",
        action="store_true",
        help="记录 profiler memory 信息（会增加 profiler 开销）",
    )
    parser.add_argument(
        "--no_trace",
        action="store_true",
        help="不导出 Chrome trace",
    )
    return parser.parse_args()


def _device_time_us(evt, attr: str) -> float:
    value = getattr(evt, attr, None)
    if value is not None:
        return float(value)

    legacy_attr = attr.replace("device_", "cuda_")
    legacy = getattr(evt, legacy_attr, None)
    if legacy is not None:
        return float(legacy)
    return 0.0


def _memory_bytes(evt, attr: str) -> int:
    value = getattr(evt, attr, None)
    if value is not None:
        return int(value)

    legacy_attr = attr.replace("device_", "cuda_")
    legacy = getattr(evt, legacy_attr, None)
    if legacy is not None:
        return int(legacy)
    return 0


def _event_row(evt) -> dict:
    return {
        "name": evt.key,
        "calls": int(getattr(evt, "count", 0)),
        "cpu_total_ms": round(float(getattr(evt, "cpu_time_total", 0.0)) / 1000.0, 3),
        "self_cpu_ms": round(float(getattr(evt, "self_cpu_time_total", 0.0)) / 1000.0, 3),
        "device_total_ms": round(_device_time_us(evt, "device_time_total") / 1000.0, 3),
        "self_device_ms": round(_device_time_us(evt, "self_device_time_total") / 1000.0, 3),
        "device_memory_mb": round(_memory_bytes(evt, "device_memory_usage") / (1024 ** 2), 3),
        "self_device_memory_mb": round(_memory_bytes(evt, "self_device_memory_usage") / (1024 ** 2), 3),
    }


def _keep_top(rows: list[dict], sort_by: str, top_k: int) -> list[dict]:
    return sorted(rows, key=lambda row: (row.get(sort_by, 0), row.get("calls", 0)), reverse=True)[:top_k]


def _merge_rows_by_name(rows: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for row in rows:
        name = row["name"]
        if name not in merged:
            merged[name] = dict(row)
            continue

        dst = merged[name]
        dst["calls"] = max(dst.get("calls", 0), row.get("calls", 0))
        for key in (
            "cpu_total_ms",
            "self_cpu_ms",
            "device_total_ms",
            "self_device_ms",
            "device_memory_mb",
            "self_device_memory_mb",
        ):
            dst[key] = max(dst.get(key, 0.0), row.get(key, 0.0))
    return list(merged.values())


def _collect_torch_operator_rows(prof, sort_by: str, top_k: int) -> list[dict]:
    rows = []
    for evt in prof.key_averages():
        name = evt.key
        if not name.startswith(("aten::", "prim::")):
            continue
        rows.append(_event_row(evt))
    rows = _merge_rows_by_name(rows)
    return _keep_top(rows, sort_by, top_k)


def _collect_custom_scope_rows(prof, sort_by: str, top_k: int) -> list[dict]:
    rows = []
    for evt in prof.key_averages():
        if not evt.key.startswith(CUSTOM_SCOPE_PREFIX):
            continue
        rows.append(_event_row(evt))
    rows = _merge_rows_by_name(rows)
    return _keep_top(rows, sort_by, top_k)


def _collect_cuda_kernel_rows(prof, sort_by: str, top_k: int) -> list[dict]:
    grouped = defaultdict(lambda: {"name": "", "calls": 0, "device_total_ms": 0.0})
    for evt in prof.events():
        if str(getattr(evt, "device_type", "")) != "DeviceType.CUDA":
            continue
        if evt.name.startswith((CUSTOM_SCOPE_PREFIX, WORKLOAD_SCOPE_PREFIX)):
            continue
        grouped[evt.name]["name"] = evt.name
        grouped[evt.name]["calls"] += 1
        grouped[evt.name]["device_total_ms"] += _device_time_us(evt, "device_time_total") / 1000.0

    rows = []
    for item in grouped.values():
        rows.append(
            {
                "name": item["name"],
                "calls": item["calls"],
                "device_total_ms": round(item["device_total_ms"], 3),
            }
        )

    return _keep_top(rows, sort_by, top_k)


def _format_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "  (empty)"

    widths = {}
    for key, title in columns:
        widths[key] = len(title)
        for row in rows:
            widths[key] = max(widths[key], len(str(row.get(key, ""))))

    header = "  " + "  ".join(title.ljust(widths[key]) for key, title in columns)
    sep = "  " + "  ".join("-" * widths[key] for key, _ in columns)
    lines = [header, sep]
    for row in rows:
        parts = []
        for key, _ in columns:
            parts.append(str(row.get(key, "")).ljust(widths[key]))
        lines.append("  " + "  ".join(parts))
    return "\n".join(lines)


def _profile_run(
    tokenizer,
    model,
    ctx,
    prompts: list,
    args,
) -> tuple[dict, torch.profiler.profile, float]:
    token_cache = HFTokenCache(tokenizer, max_entries=args.token_cache_size)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=args.record_shapes,
        profile_memory=args.profile_memory,
        with_stack=False,
        acc_events=True,
    ) as prof:
        with record_function(f"{WORKLOAD_SCOPE_PREFIX}benchmark_profiled_run"):
            stats = run_benchmark(
                tokenizer,
                model,
                ctx,
                prompts,
                token_cache=token_cache,
                use_chat_template=args.use_chat_template,
                max_new_tokens=args.max_new_tokens,
            )
    torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0
    return stats, prof, elapsed_sec


def _warmup(
    tokenizer,
    model,
    ctx,
    prompts: list,
    args,
) -> None:
    if not prompts:
        return

    print(f"[Warmup] 使用 {len(prompts)} 条 prompt 进行热身...")
    warmup_cache = HFTokenCache(tokenizer, max_entries=args.token_cache_size)
    run_benchmark(
        tokenizer,
        model,
        ctx,
        prompts,
        token_cache=warmup_cache,
        use_chat_template=args.use_chat_template,
        max_new_tokens=args.max_new_tokens,
    )
    torch.cuda.synchronize()


def _build_summary(
    args,
    route,
    stats: dict,
    prompts_profiled: list,
    profile_elapsed_sec: float,
    torch_ops: list[dict],
    custom_scopes: list[dict],
    cuda_kernels: list[dict],
    output_dir: Path,
) -> dict:
    return {
        "run_config": {
            "cwd": os.getcwd(),
            "model_path": args.model_path,
            "prompt_file": args.prompt_file,
            "output_root": args.output_root,
            "output_dir": str(output_dir),
            "run_name": output_dir.name,
            "num_blocks": args.num_blocks,
            "max_new_tokens": args.max_new_tokens,
            "warmup_prompts": args.warmup_prompts,
            "profile_prompts": len(prompts_profiled),
            "quantization": args.quantization or "fp16",
            "compile_ffn": args.compile_ffn,
            "fuse_decode": args.fuse_decode,
            "flash_prefill": args.flash_prefill,
            "use_chat_template": args.use_chat_template,
            "record_shapes": args.record_shapes,
            "profile_memory": args.profile_memory,
            "sort_by": args.sort_by,
            "top_k": args.top_k,
            "backend": route.backend,
            "model_format": route.model_format,
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "profiled_prompt_ids": [
            item.get("id", idx) if isinstance(item, dict) else idx
            for idx, item in enumerate(prompts_profiled)
        ],
        "profile_elapsed_sec": round(profile_elapsed_sec, 3),
        "benchmark_stats": stats,
        "custom_scope_summary": custom_scopes,
        "torch_operator_summary": torch_ops,
        "cuda_kernel_summary": cuda_kernels,
    }


def _write_outputs(output_dir: Path, summary: dict, no_trace: bool, prof) -> tuple[Path, Path, Path | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = output_dir / "profile_summary.json"
    summary_txt_path = output_dir / "profile_summary.txt"
    trace_path = None if no_trace else output_dir / "chrome_trace.json"

    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    txt_parts = [
        "================ Operator Profiling Summary ================",
        "",
        "[Run Config]",
        json.dumps(summary["run_config"], ensure_ascii=False, indent=2),
        "",
        "[Environment]",
        json.dumps(summary["environment"], ensure_ascii=False, indent=2),
        "",
        "[Benchmark Stats]",
        json.dumps(summary["benchmark_stats"], ensure_ascii=False, indent=2),
        "",
        "[Custom Scope Summary]",
        _format_table(
            summary["custom_scope_summary"],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
                ("self_device_ms", "self_device_ms"),
                ("cpu_total_ms", "cpu_total_ms"),
            ],
        ),
        "",
        "[Top Torch Operators]",
        _format_table(
            summary["torch_operator_summary"],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
                ("self_device_ms", "self_device_ms"),
                ("cpu_total_ms", "cpu_total_ms"),
            ],
        ),
        "",
        "[Top CUDA Kernels]",
        _format_table(
            summary["cuda_kernel_summary"],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
            ],
        ),
        "",
    ]
    with summary_txt_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(txt_parts))

    if trace_path is not None:
        prof.export_chrome_trace(str(trace_path))

    return summary_json_path, summary_txt_path, trace_path


def _resolve_output_dir(args) -> Path:
    if args.output_dir:
        return Path(args.output_dir).resolve()

    output_root = Path(args.output_root).resolve()
    run_name = args.run_name
    if not run_name:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    return output_root / run_name


def main():
    args = parse_args()
    route = detect_model_route(args.model_path)
    if route.backend != "hf":
        raise ValueError(
            f"profile_operators.py 当前仅支持 HF 路径，检测到 backend={route.backend}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到 CUDA，无法统计 GPU 算子时间")

    prompts = load_prompts(args.prompt_file)
    if not prompts:
        raise ValueError(f"prompt 文件为空: {args.prompt_file}")

    warmup_count = max(args.warmup_prompts, 0)
    if args.profile_prompts <= 0:
        profiled_prompts = prompts[warmup_count:]
    else:
        profiled_prompts = prompts[warmup_count:warmup_count + args.profile_prompts]

    if not profiled_prompts:
        raise ValueError("没有可用于 profiling 的 prompt；请调小 --warmup_prompts 或调大 --profile_prompts")

    tokenizer, model = load_model(args.model_path, quantization=args.quantization)
    ctx = build_paged_context(model, num_blocks=args.num_blocks)
    install_paged_attention(
        model,
        ctx,
        fuse_kv=args.fuse_decode,
        fuse_qkv=args.fuse_decode,
        flash_prefill=args.flash_prefill,
    )
    install_fused_decode_ops(model, ctx, enabled=args.fuse_decode)
    install_torch_compile_ffn(
        model,
        ctx=ctx,
        enabled=args.compile_ffn,
        decode_only=True,
    )

    warmup_prompts = prompts[:warmup_count]
    _warmup(tokenizer, model, ctx, warmup_prompts, args)

    print(f"[Profile] 正式 profiling 的 prompt 数: {len(profiled_prompts)}")
    stats, prof, profile_elapsed_sec = _profile_run(
        tokenizer,
        model,
        ctx,
        profiled_prompts,
        args,
    )
    stats["backend"] = "hf"
    stats["model_format"] = route.model_format

    output_dir = _resolve_output_dir(args)
    torch_ops = _collect_torch_operator_rows(prof, args.sort_by, args.top_k)
    custom_scopes = _collect_custom_scope_rows(prof, args.sort_by, args.top_k)
    cuda_kernels = _collect_cuda_kernel_rows(prof, args.sort_by, args.top_k)
    summary = _build_summary(
        args=args,
        route=route,
        stats=stats,
        prompts_profiled=profiled_prompts,
        profile_elapsed_sec=profile_elapsed_sec,
        torch_ops=torch_ops,
        custom_scopes=custom_scopes,
        cuda_kernels=cuda_kernels,
        output_dir=output_dir,
    )
    summary_json_path, summary_txt_path, trace_path = _write_outputs(
        output_dir=output_dir,
        summary=summary,
        no_trace=args.no_trace,
        prof=prof,
    )

    print_stats(stats)
    print("\n[Profile Summary] 自定义热点（Top 10）")
    print(
        _format_table(
            custom_scopes[:10],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
                ("self_device_ms", "self_device_ms"),
                ("cpu_total_ms", "cpu_total_ms"),
            ],
        )
    )
    print("\n[Profile Summary] Torch 算子（Top 10）")
    print(
        _format_table(
            torch_ops[:10],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
                ("self_device_ms", "self_device_ms"),
                ("cpu_total_ms", "cpu_total_ms"),
            ],
        )
    )
    print("\n[Profile Summary] CUDA kernel（Top 10）")
    print(
        _format_table(
            cuda_kernels[:10],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("device_total_ms", "device_total_ms"),
            ],
        )
    )
    print(f"\n[INFO] JSON 汇总已保存: {summary_json_path}")
    print(f"[INFO] 文本汇总已保存: {summary_txt_path}")
    if trace_path is not None:
        print(f"[INFO] Chrome trace 已保存: {trace_path}")


if __name__ == "__main__":
    main()
