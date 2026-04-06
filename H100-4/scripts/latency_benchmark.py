#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.config import load_app_config
from h1004.distributed import ParallelContext
from h1004.metrics import ServiceMetrics
from h1004.runtime import QwenRuntime
from h1004.scheduler import DistributedExecutor, InferenceScheduler


DEFAULT_CASES = ("512:128", "2048:128", "2048:512")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latency-oriented benchmark for H100-4")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--repeat-runs", type=int, default=3)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--cases", nargs="*", default=list(DEFAULT_CASES))
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="你是一个严谨的推理框架助手。只输出最终回答，不要输出思考过程。",
    )
    return parser.parse_args()


def parse_case(case_spec: str) -> tuple[int, int]:
    left, right = case_spec.split(":", 1)
    return int(left), int(right)


def build_prompt(tokenizer, target_tokens: int) -> str:
    seed = "这是一个用于单请求延迟评测的测试提示，请保持回答简洁准确。"
    pieces: list[str] = []
    while True:
        pieces.append(seed)
        prompt = "\n".join(pieces)
        token_count = len(tokenizer.encode(prompt, add_special_tokens=False))
        if token_count >= target_tokens:
            return prompt


def summarize_results(results: list[dict]) -> dict[str, float]:
    metrics = {
        "ttft_ms": [item["metrics"]["ttft_ms"] for item in results],
        "service_latency_ms": [item["metrics"]["service_latency_ms"] for item in results],
        "decode_tps": [item["metrics"]["decode_tps"] for item in results],
        "prefill_ms": [item["metrics"].get("prefill_ms", 0.0) for item in results],
        "decode_ms": [item["metrics"].get("decode_ms", 0.0) for item in results],
        "decode_ms_per_token": [item["metrics"].get("decode_ms_per_token", 0.0) for item in results],
        "expert_dispatch_ms": [item["metrics"].get("expert_dispatch_ms", 0.0) for item in results],
        "ep_comm_ms": [item["metrics"].get("ep_comm_ms", 0.0) for item in results],
        "scheduler_cmd_ms": [item["metrics"].get("scheduler_cmd_ms", 0.0) for item in results],
        "peak_cuda_mem_gb": [item["metrics"].get("peak_cuda_mem_gb", 0.0) for item in results],
    }
    summary = {}
    for key, values in metrics.items():
        summary[f"avg_{key}"] = round(statistics.fmean(values), 2) if values else 0.0
        summary[f"max_{key}"] = round(max(values), 2) if values else 0.0
    return summary


def main() -> None:
    args = parse_args()
    cfg = load_app_config(args.config)
    parallel_ctx = None
    executor = None
    scheduler = None
    try:
        parallel_ctx = ParallelContext.from_config(cfg.distributed)
        runtime = QwenRuntime(cfg, parallel_ctx)
        executor = DistributedExecutor(runtime, parallel_ctx)

        if not parallel_ctx.is_rank0:
            executor.worker_loop()
            return

        scheduler = InferenceScheduler(
            runtime=runtime,
            executor=executor,
            config=cfg.scheduler,
            metrics=ServiceMetrics(),
        )

        rows: list[dict[str, object]] = []
        case_payloads: list[dict[str, object]] = []

        for case_spec in args.cases:
            prompt_tokens, max_new_tokens = parse_case(case_spec)
            prompt = build_prompt(runtime.tokenizer, prompt_tokens)

            for _ in range(args.warmup_runs):
                warmup = scheduler.submit(
                    prompt=prompt,
                    system_prompt=args.system_prompt,
                    max_new_tokens=max_new_tokens,
                    stream=False,
                    use_chat_template=True,
                    stop_token_ids=set(),
                )
                warmup.wait(cfg.scheduler.request_timeout_sec)

            results = []
            for run_idx in range(args.repeat_runs):
                runtime.reset_profiler()
                handle = scheduler.submit(
                    prompt=prompt,
                    system_prompt=args.system_prompt,
                    max_new_tokens=max_new_tokens,
                    stream=False,
                    use_chat_template=True,
                    stop_token_ids=set(),
                )
                result = handle.wait(cfg.scheduler.request_timeout_sec)
                result["benchmark_case"] = {
                    "prompt_target_tokens": prompt_tokens,
                    "max_new_tokens": max_new_tokens,
                    "run_index": run_idx,
                }
                results.append(result)
                rows.append(
                    {
                        "case": case_spec,
                        "run_index": run_idx,
                        "prompt_tokens": result["usage"]["prompt_tokens"],
                        "completion_tokens": result["usage"]["completion_tokens"],
                        "ttft_ms": result["metrics"]["ttft_ms"],
                        "service_latency_ms": result["metrics"]["service_latency_ms"],
                        "decode_tps": result["metrics"]["decode_tps"],
                        "prefill_ms": result["metrics"].get("prefill_ms", 0.0),
                        "decode_ms": result["metrics"].get("decode_ms", 0.0),
                        "decode_ms_per_token": result["metrics"].get("decode_ms_per_token", 0.0),
                        "expert_dispatch_ms": result["metrics"].get("expert_dispatch_ms", 0.0),
                        "ep_comm_ms": result["metrics"].get("ep_comm_ms", 0.0),
                        "scheduler_cmd_ms": result["metrics"].get("scheduler_cmd_ms", 0.0),
                        "peak_cuda_mem_gb": result["metrics"].get("peak_cuda_mem_gb", 0.0),
                    }
                )

            case_payloads.append(
                {
                    "case": case_spec,
                    "prompt_target_tokens": prompt_tokens,
                    "max_new_tokens": max_new_tokens,
                    "summary": summarize_results(results),
                    "runs": results,
                }
            )

        json_payload = {
            "config": args.config,
            "repeat_runs": args.repeat_runs,
            "warmup_runs": args.warmup_runs,
            "cases": case_payloads,
        }
        output_json = Path(args.output_json)
        output_json.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        output_csv = Path(args.output_csv) if args.output_csv else output_json.with_suffix(".csv")
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "case",
                    "run_index",
                    "prompt_tokens",
                    "completion_tokens",
                    "ttft_ms",
                    "service_latency_ms",
                    "decode_tps",
                    "prefill_ms",
                    "decode_ms",
                    "decode_ms_per_token",
                    "expert_dispatch_ms",
                    "ep_comm_ms",
                    "scheduler_cmd_ms",
                    "peak_cuda_mem_gb",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
    finally:
        if scheduler is not None:
            scheduler.shutdown()
        if executor is not None and parallel_ctx is not None and parallel_ctx.is_rank0:
            executor.stop_workers()
        if parallel_ctx is not None:
            parallel_ctx.destroy()


if __name__ == "__main__":
    main()
