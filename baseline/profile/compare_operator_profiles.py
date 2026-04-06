#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_operator_profiles.py
============================
在同一份 prompt 数据上，对多种推理实现做算子级 profiling，并生成横向对比结果。

当前支持的方法：
  - baseline_paged : 本项目当前 baseline / Triton PagedAttention 路径
  - hf_sdpa        : Transformers 原生模型，attention 使用 SDPA
  - hf_eager       : Transformers 原生模型，attention 使用 eager
  - vllm_eager     : vLLM 官方库，eager 模式 + vLLM 内建 torch profiler
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parent
BASELINE_DIR = PROFILE_DIR.parent / "baseline"
for path in (PROFILE_DIR, BASELINE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend_router import detect_model_route
from config import DEVICE, DTYPE
from inference import _eos_token_ids, _phase_metrics
from profile_operators import (
    _collect_cuda_kernel_rows,
    _collect_custom_scope_rows,
    _collect_torch_operator_rows,
    _format_table,
    _write_outputs,
)
from token_cache import HFTokenCache
from benchmark import load_prompts


DEFAULT_PROMPT_FILE = BASELINE_DIR / "simple_prompt_tests" / "prompts_small5.jsonl"
DEFAULT_OUTPUT_ROOT = PROFILE_DIR / "profile_compare_runs"
PROFILE_OPERATORS_SCRIPT = PROFILE_DIR / "profile_operators.py"
SUPPORTED_METHODS = ("baseline_paged", "hf_sdpa", "hf_eager", "vllm_eager")


def parse_args():
    parser = argparse.ArgumentParser(description="对多种推理实现做统一的算子级 profiling 对比")
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
        help="jsonl prompt 文件路径",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help="统一对比结果输出根目录",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="本次对比 run 的目录名；不传则自动生成时间戳目录",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="baseline_paged,hf_sdpa,vllm_eager",
        help=f"逗号分隔的方法列表，可选值：{', '.join(SUPPORTED_METHODS)}",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=16,
        help="最大生成 token 数",
    )
    parser.add_argument(
        "--warmup_prompts",
        type=int,
        default=1,
        help="每种方法在 profiling 前用于预热的 prompt 数量",
    )
    parser.add_argument(
        "--profile_prompts",
        type=int,
        default=2,
        help="每种方法正式纳入 profiling 的 prompt 数量；<=0 表示用全部剩余 prompt",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="每种方法保留的 TopK 算子数",
    )
    parser.add_argument(
        "--sort_by",
        type=str,
        default="device_total_ms",
        choices=["device_total_ms", "self_device_ms", "cpu_total_ms", "calls"],
        help="对 torch profiler 汇总行的排序字段",
    )
    parser.add_argument(
        "--use_chat_template",
        action="store_true",
        help="按 chat template 格式化 prompt",
    )
    parser.add_argument(
        "--record_shapes",
        action="store_true",
        help="记录 shape（会增加 profiler 开销）",
    )
    parser.add_argument(
        "--profile_memory",
        action="store_true",
        help="记录 profiler memory（会增加 profiler 开销）",
    )
    parser.add_argument(
        "--no_trace",
        action="store_true",
        help="不导出 trace",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help="某个方法失败时继续其他方法，最后统一汇报错误",
    )
    parser.add_argument(
        "--vllm_gpu_memory_utilization",
        type=float,
        default=0.75,
        help="vLLM 的 gpu_memory_utilization",
    )
    return parser.parse_args()


def _resolve_output_dir(args) -> Path:
    run_name = args.run_name or datetime.now().strftime("compare_%Y%m%d_%H%M%S")
    return Path(args.output_root).resolve() / run_name


def _parse_methods(raw_methods: str) -> list[str]:
    methods = [item.strip() for item in raw_methods.split(",") if item.strip()]
    invalid = [item for item in methods if item not in SUPPORTED_METHODS]
    if invalid:
        raise ValueError(f"不支持的方法: {invalid}；可选值: {', '.join(SUPPORTED_METHODS)}")
    if not methods:
        raise ValueError("--methods 不能为空")
    return methods


def _select_prompt_slices(prompts: list, warmup_count: int, profile_count: int) -> tuple[list, list]:
    warmup = prompts[: max(warmup_count, 0)]
    if profile_count <= 0:
        profiled = prompts[max(warmup_count, 0):]
    else:
        profiled = prompts[max(warmup_count, 0): max(warmup_count, 0) + profile_count]
    if not profiled:
        raise ValueError("没有可用于 profiling 的 prompt；请调整 warmup/profile 配置")
    return warmup, profiled


def _base_summary(
    *,
    method: str,
    args,
    output_dir: Path,
    benchmark_stats: dict,
    torch_ops: list[dict],
    custom_scopes: list[dict],
    cuda_kernels: list[dict],
    profile_elapsed_sec: float,
    extra: dict | None = None,
) -> dict:
    summary = {
        "run_config": {
            "method": method,
            "model_path": args.model_path,
            "prompt_file": args.prompt_file,
            "output_root": args.output_root,
            "output_dir": str(output_dir),
            "run_name": output_dir.name,
            "warmup_prompts": args.warmup_prompts,
            "profile_prompts": args.profile_prompts,
            "max_new_tokens": args.max_new_tokens,
            "use_chat_template": args.use_chat_template,
            "record_shapes": args.record_shapes,
            "profile_memory": args.profile_memory,
            "sort_by": args.sort_by,
            "top_k": args.top_k,
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "profile_elapsed_sec": round(profile_elapsed_sec, 3),
        "benchmark_stats": benchmark_stats,
        "custom_scope_summary": custom_scopes,
        "torch_operator_summary": torch_ops,
        "cuda_kernel_summary": cuda_kernels,
    }
    if extra:
        summary.update(extra)
    return summary


def _format_prompt_entries(token_cache: HFTokenCache, prompts: list, use_chat_template: bool) -> list:
    entries = []
    for item in prompts:
        prompt = item["prompt"] if isinstance(item, dict) else str(item)
        entries.append(
            token_cache.encode_prompt(
                prompt,
                apply_chat_template=use_chat_template,
            )
        )
    return entries


def _run_hf_native_single(
    tokenizer,
    model,
    cache_entry,
    *,
    max_new_tokens: int,
) -> dict:
    input_ids = cache_entry.input_ids.unsqueeze(0).to(DEVICE)
    attention_mask = cache_entry.attention_mask.unsqueeze(0).to(DEVICE)
    eos_ids = _eos_token_ids(tokenizer)

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )
    logits = out.logits
    past_key_values = out.past_key_values

    next_tokens = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ttft_time = time.perf_counter()

    generated = [next_tokens.item()]
    finished = next_tokens.item() in eos_ids

    for _ in range(max_new_tokens - 1):
        if finished:
            break

        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, 1), dtype=attention_mask.dtype, device=attention_mask.device),
            ],
            dim=1,
        )
        out = model(
            input_ids=next_tokens,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        next_tokens = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok = next_tokens.item()
        generated.append(tok)
        if tok in eos_ids:
            finished = True

    torch.cuda.synchronize()
    t_end = time.perf_counter()

    total_ms = (t_end - t_start) * 1000.0
    ttft_ms = (ttft_time - t_start) * 1000.0
    phase_metrics = _phase_metrics(
        input_tokens=cache_entry.prompt_tokens,
        output_tokens=len(generated),
        prefill_ms=ttft_ms,
        total_ms=total_ms,
    )
    return {
        "prompt": cache_entry.prompt,
        "input_tokens": cache_entry.prompt_tokens,
        "output_tokens": len(generated),
        "output": tokenizer.decode(generated, skip_special_tokens=True),
        "ttft_ms": round(ttft_ms, 2),
        "total_latency_ms": round(total_ms, 2),
        "throughput_tps": round(len(generated) / total_ms * 1000.0, 2) if total_ms > 0 else 0.0,
        **phase_metrics,
    }


def _run_hf_native_benchmark(
    tokenizer,
    model,
    cache_entries: list,
    *,
    max_new_tokens: int,
) -> dict:
    latencies = []
    ttfts = []
    prefill_ms = []
    decode_ms = []
    total_in = 0
    total_out = 0
    total_decode_tokens = 0

    torch.cuda.reset_peak_memory_stats(DEVICE)
    wall_start = time.perf_counter()

    for entry in cache_entries:
        res = _run_hf_native_single(
            tokenizer,
            model,
            entry,
            max_new_tokens=max_new_tokens,
        )
        latencies.append(res["total_latency_ms"])
        ttfts.append(res["ttft_ms"])
        prefill_ms.append(res["prefill_latency_ms"])
        decode_ms.append(res["decode_latency_ms"])
        total_in += res["input_tokens"]
        total_out += res["output_tokens"]
        total_decode_tokens += res["decode_tokens"]

    wall_time = time.perf_counter() - wall_start
    return {
        "total_prompts": len(cache_entries),
        "total_output_tokens": total_out,
        "wall_time_sec": round(wall_time, 2),
        "max_new_tokens_cfg": max_new_tokens,
        "overall_throughput_tps": round(total_out / wall_time, 2) if wall_time > 0 else 0.0,
        "overall_prefill_tps": round(total_in / (sum(prefill_ms) / 1000), 2) if sum(prefill_ms) > 0 else 0.0,
        "overall_decode_tps": round(total_decode_tokens / (sum(decode_ms) / 1000), 2)
        if sum(decode_ms) > 0 and total_decode_tokens > 0 else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p50_latency_ms": round(float(torch.tensor(latencies).quantile(0.5).item()), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(torch.tensor(latencies).quantile(0.95).item()), 2) if latencies else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0,
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 3),
    }


def _profile_hf_method(method: str, args, output_dir: Path, prompts_warmup: list, prompts_profiled: list) -> dict:
    route = detect_model_route(args.model_path)
    if route.backend != "hf" or route.model_format != "hf_dir":
        raise ValueError(f"{method} 当前仅支持 HF 目录模型，检测到 {route.backend}/{route.model_format}")

    attn_impl = "sdpa" if method == "hf_sdpa" else "eager"
    tokenizer = AutoTokenizer.from_pretrained(
        route.loader_path,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        route.loader_path,
        trust_remote_code=True,
        torch_dtype=DTYPE,
        device_map={"": DEVICE},
        attn_implementation=attn_impl,
    )
    model.eval()

    token_cache = HFTokenCache(tokenizer)
    warmup_entries = _format_prompt_entries(token_cache, prompts_warmup, args.use_chat_template)
    profiled_entries = _format_prompt_entries(token_cache, prompts_profiled, args.use_chat_template)

    if warmup_entries:
        print(f"[{method}] warmup prompts={len(warmup_entries)}")
        _run_hf_native_benchmark(
            tokenizer,
            model,
            warmup_entries,
            max_new_tokens=args.max_new_tokens,
        )
        torch.cuda.synchronize()

    print(f"[{method}] profile prompts={len(profiled_entries)}")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=args.record_shapes,
        profile_memory=args.profile_memory,
        with_stack=False,
        acc_events=True,
    ) as prof:
        benchmark_stats = _run_hf_native_benchmark(
            tokenizer,
            model,
            profiled_entries,
            max_new_tokens=args.max_new_tokens,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    benchmark_stats.update(token_cache.stats())
    benchmark_stats["backend"] = "hf_native"
    benchmark_stats["model_format"] = route.model_format
    benchmark_stats["attn_implementation"] = attn_impl

    torch_ops = _collect_torch_operator_rows(prof, args.sort_by, args.top_k)
    custom_scopes = _collect_custom_scope_rows(prof, args.sort_by, args.top_k)
    cuda_kernels = _collect_cuda_kernel_rows(prof, args.sort_by, args.top_k)
    summary = _base_summary(
        method=method,
        args=args,
        output_dir=output_dir,
        benchmark_stats=benchmark_stats,
        torch_ops=torch_ops,
        custom_scopes=custom_scopes,
        cuda_kernels=cuda_kernels,
        profile_elapsed_sec=elapsed,
        extra={"profiled_prompt_ids": [item.get("id", idx) if isinstance(item, dict) else idx for idx, item in enumerate(prompts_profiled)]},
    )
    _write_outputs(output_dir, summary, args.no_trace, prof)
    return summary


def _time_to_ms(text: str) -> float:
    raw = text.strip()
    if not raw or raw in {"--", "N/A"}:
        return 0.0
    match = re.match(r"([0-9.]+)\s*([a-zA-Z]+)", raw)
    if not match:
        return 0.0
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "us":
        return value / 1000.0
    if unit == "ms":
        return value
    if unit == "s":
        return value * 1000.0
    if unit == "ns":
        return value / 1_000_000.0
    return 0.0


def _parse_vllm_profiler_table(table_path: Path, top_k: int) -> list[dict]:
    if not table_path.exists():
        return []

    lines = table_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    header = None
    rows = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Name"):
            header = re.split(r"\s{2,}", stripped)
            continue
        if header is None:
            continue
        if stripped.startswith("Self CPU time total:") or stripped.startswith("Self CUDA time total:"):
            break
        if set(stripped) == {"-"}:
            continue

        parts = re.split(r"\s{2,}", stripped)
        if len(parts) < len(header):
            continue
        if len(parts) > len(header):
            fixed = ["  ".join(parts[: len(parts) - len(header) + 1])]
            fixed.extend(parts[len(parts) - len(header) + 1 :])
            parts = fixed

        row = dict(zip(header, parts))
        if not row.get("Name") or row["Name"].startswith("-"):
            continue
        calls_text = row.get("# of Calls", "0").replace(",", "").strip()
        try:
            calls = int(calls_text)
        except ValueError:
            continue

        rows.append(
            {
                "name": row.get("Name", ""),
                "calls": calls,
                "cpu_total_ms": round(_time_to_ms(row.get("CPU total", "0us")), 3),
                "self_cpu_ms": round(_time_to_ms(row.get("Self CPU", "0us")), 3),
                "device_total_ms": round(_time_to_ms(row.get("CUDA total", row.get("XPU total", "0us"))), 3),
                "self_device_ms": round(_time_to_ms(row.get("Self CUDA", row.get("Self XPU", "0us"))), 3),
            }
        )

    rows.sort(key=lambda item: (item["self_device_ms"], item["device_total_ms"], item["calls"]), reverse=True)
    return rows[:top_k]


def _write_vllm_outputs(output_dir: Path, summary: dict) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = output_dir / "profile_summary.json"
    summary_txt_path = output_dir / "profile_summary.txt"

    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    sections = [
        "================ vLLM Profiling Summary ================",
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
        "[Top Parsed vLLM Profiler Rows]",
        _format_table(
            summary["torch_operator_summary"],
            [
                ("name", "name"),
                ("calls", "calls"),
                ("self_device_ms", "self_device_ms"),
                ("device_total_ms", "device_total_ms"),
                ("cpu_total_ms", "cpu_total_ms"),
            ],
        ),
        "",
    ]
    with summary_txt_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(sections))
    return summary_json_path, summary_txt_path


def _profile_vllm_method(args, output_dir: Path, prompts_warmup: list, prompts_profiled: list) -> dict:
    from vllm import LLM, SamplingParams

    route = detect_model_route(args.model_path)
    if route.backend != "hf":
        raise ValueError("vllm_eager 当前仅支持 HF 格式模型")

    tokenizer = AutoTokenizer.from_pretrained(
        route.loader_path,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    token_cache = HFTokenCache(tokenizer)
    warmup_entries = _format_prompt_entries(token_cache, prompts_warmup, args.use_chat_template)
    profiled_entries = _format_prompt_entries(token_cache, prompts_profiled, args.use_chat_template)
    warmup_prompts = [entry.formatted_prompt for entry in warmup_entries]
    profiled_prompts = [entry.formatted_prompt for entry in profiled_entries]

    profiler_dir = output_dir / "vllm_torch_profiler"
    profiler_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="float16",
        tensor_parallel_size=1,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        enforce_eager=True,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(profiler_dir.resolve()),
            "torch_profiler_use_gzip": False,
            "torch_profiler_record_shapes": args.record_shapes,
            "torch_profiler_with_memory": args.profile_memory,
            "torch_profiler_dump_cuda_time_total": True,
            "ignore_frontend": True,
        },
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
    )

    if warmup_prompts:
        print(f"[vllm_eager] warmup prompts={len(warmup_prompts)}")
        llm.generate(warmup_prompts, sampling_params, use_tqdm=False)

    print(f"[vllm_eager] profile prompts={len(profiled_prompts)}")
    start = time.perf_counter()
    llm.start_profile("vllm_eager")
    outputs = llm.generate(profiled_prompts, sampling_params, use_tqdm=False)
    llm.stop_profile()
    elapsed = time.perf_counter() - start

    total_out = 0
    for item in outputs:
        if item.outputs:
            total_out += len(item.outputs[0].token_ids)

    total_in = sum(entry.prompt_tokens for entry in profiled_entries)
    benchmark_stats = {
        "total_prompts": len(profiled_entries),
        "total_output_tokens": total_out,
        "wall_time_sec": round(elapsed, 2),
        "max_new_tokens_cfg": args.max_new_tokens,
        "overall_throughput_tps": round(total_out / elapsed, 2) if elapsed > 0 else 0.0,
        "overall_prefill_tps": None,
        "overall_decode_tps": None,
        "avg_latency_ms": round(elapsed * 1000.0 / len(profiled_entries), 2) if profiled_entries else 0.0,
        "peak_gpu_mem_gb": None,
        "backend": "vllm",
        "model_format": route.model_format,
        "input_tokens_total": total_in,
    }

    table_path = profiler_dir / "profiler_out_0.txt"
    profiler_rows = _parse_vllm_profiler_table(table_path, args.top_k)
    custom_scopes = [
        row for row in profiler_rows
        if ":" in row["name"] and not row["name"].startswith(("aten::", "ampere_", "void ", "triton_"))
    ][: args.top_k]
    trace_files = sorted(str(path) for path in profiler_dir.glob("**/*") if path.is_file() and path.name != "profiler_out_0.txt")

    summary = _base_summary(
        method="vllm_eager",
        args=args,
        output_dir=output_dir,
        benchmark_stats=benchmark_stats,
        torch_ops=profiler_rows,
        custom_scopes=custom_scopes,
        cuda_kernels=[],
        profile_elapsed_sec=elapsed,
        extra={
            "profiled_prompt_ids": [item.get("id", idx) if isinstance(item, dict) else idx for idx, item in enumerate(prompts_profiled)],
            "vllm_profiler_table_path": str(table_path),
            "vllm_trace_files": trace_files,
        },
    )
    _write_vllm_outputs(output_dir, summary)

    try:
        llm.llm_engine.shutdown()
    except Exception:
        pass
    return summary


def _run_baseline_subprocess(args, output_dir: Path) -> dict:
    cmd = [
        sys.executable,
        str(PROFILE_OPERATORS_SCRIPT),
        "--model_path",
        args.model_path,
        "--prompt_file",
        args.prompt_file,
        "--output_dir",
        str(output_dir),
        "--warmup_prompts",
        str(args.warmup_prompts),
        "--profile_prompts",
        str(args.profile_prompts),
        "--max_new_tokens",
        str(args.max_new_tokens),
        "--top_k",
        str(args.top_k),
        "--sort_by",
        args.sort_by,
    ]
    if args.use_chat_template:
        cmd.append("--use_chat_template")
    if args.record_shapes:
        cmd.append("--record_shapes")
    if args.profile_memory:
        cmd.append("--profile_memory")
    if args.no_trace:
        cmd.append("--no_trace")

    subprocess.run(cmd, check=True, cwd=str(PROFILE_DIR))
    summary_path = output_dir / "profile_summary.json"
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _method_overview(method: str, summary: dict | None, status: str, error: str | None = None) -> dict:
    if summary is None:
        return {
            "method": method,
            "status": status,
            "error": error,
        }

    bench = summary.get("benchmark_stats", {})
    top_torch = _pick_meaningful_row(summary.get("torch_operator_summary") or [])
    top_custom = (summary.get("custom_scope_summary") or [{}])[0]
    top_cuda = (summary.get("cuda_kernel_summary") or [{}])[0]
    return {
        "method": method,
        "status": status,
        "output_dir": summary.get("run_config", {}).get("output_dir"),
        "wall_time_sec": bench.get("wall_time_sec"),
        "overall_throughput_tps": bench.get("overall_throughput_tps"),
        "avg_latency_ms": bench.get("avg_latency_ms"),
        "peak_gpu_mem_gb": bench.get("peak_gpu_mem_gb"),
        "top_torch_op": top_torch.get("name"),
        "top_torch_device_ms": top_torch.get("device_total_ms"),
        "top_custom_op": top_custom.get("name"),
        "top_custom_device_ms": top_custom.get("device_total_ms"),
        "top_cuda_kernel": top_cuda.get("name"),
        "top_cuda_device_ms": top_cuda.get("device_total_ms"),
    }


def _pick_meaningful_row(rows: list[dict]) -> dict:
    skip_prefixes = (
        "execute_context_",
        "Runtime Triggered Module Loading",
        "Lazy Function Loading",
        "Activity Buffer Request",
    )
    for row in rows:
        name = row.get("name", "")
        if name.startswith(skip_prefixes):
            continue
        return row
    return rows[0] if rows else {}


def _write_compare_outputs(output_dir: Path, compare_summary: dict) -> None:
    compare_json = output_dir / "compare_summary.json"
    compare_txt = output_dir / "compare_summary.txt"
    with compare_json.open("w", encoding="utf-8") as f:
        json.dump(compare_summary, f, ensure_ascii=False, indent=2)

    sections = [
        "================ Operator Compare Summary ================",
        "",
        "[Run Config]",
        json.dumps(compare_summary["run_config"], ensure_ascii=False, indent=2),
        "",
        "[Method Overview]",
        _format_table(
            compare_summary["method_overview"],
            [
                ("method", "method"),
                ("status", "status"),
                ("overall_throughput_tps", "throughput_tps"),
                ("avg_latency_ms", "avg_latency_ms"),
                ("peak_gpu_mem_gb", "peak_gpu_mem_gb"),
                ("top_torch_op", "top_torch_op"),
            ],
        ),
        "",
        "[Method Paths]",
        "\n".join(
            f"  {item['method']}: {item.get('output_dir', item.get('error', ''))}"
            for item in compare_summary["method_overview"]
        ),
        "",
    ]
    with compare_txt.open("w", encoding="utf-8") as f:
        f.write("\n".join(sections))


def main():
    args = parse_args()
    methods = _parse_methods(args.methods)
    output_dir = _resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_prompts(args.prompt_file)
    prompts_warmup, prompts_profiled = _select_prompt_slices(
        prompts,
        args.warmup_prompts,
        args.profile_prompts,
    )

    method_summaries: dict[str, dict] = {}
    method_overview = []

    for method in methods:
        method_dir = output_dir / method
        print(f"\n[Compare] 开始方法: {method}")
        try:
            if method == "baseline_paged":
                summary = _run_baseline_subprocess(args, method_dir)
            elif method in {"hf_sdpa", "hf_eager"}:
                summary = _profile_hf_method(
                    method,
                    args,
                    method_dir,
                    prompts_warmup,
                    prompts_profiled,
                )
            elif method == "vllm_eager":
                summary = _profile_vllm_method(
                    args,
                    method_dir,
                    prompts_warmup,
                    prompts_profiled,
                )
            else:
                raise ValueError(f"未实现的方法: {method}")

            method_summaries[method] = summary
            method_overview.append(_method_overview(method, summary, status="ok"))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            method_overview.append(_method_overview(method, None, status="failed", error=error))
            if not args.continue_on_error:
                raise
            print(f"[WARN] 方法 {method} 失败，已继续后续方法: {error}")

    compare_summary = {
        "run_config": {
            "model_path": args.model_path,
            "prompt_file": args.prompt_file,
            "output_dir": str(output_dir),
            "methods": methods,
            "warmup_prompts": args.warmup_prompts,
            "profile_prompts": args.profile_prompts,
            "max_new_tokens": args.max_new_tokens,
            "top_k": args.top_k,
            "sort_by": args.sort_by,
            "use_chat_template": args.use_chat_template,
        },
        "method_overview": method_overview,
        "method_summaries": method_summaries,
    }
    _write_compare_outputs(output_dir, compare_summary)

    print("\n[Compare Summary]")
    print(
        _format_table(
            method_overview,
            [
                ("method", "method"),
                ("status", "status"),
                ("overall_throughput_tps", "throughput_tps"),
                ("avg_latency_ms", "avg_latency_ms"),
                ("peak_gpu_mem_gb", "peak_gpu_mem_gb"),
                ("top_torch_op", "top_torch_op"),
            ],
        )
    )
    print(f"\n[INFO] 对比结果目录: {output_dir}")


if __name__ == "__main__":
    main()
