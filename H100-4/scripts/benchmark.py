#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.config import load_app_config
from h1004.distributed import ParallelContext
from h1004.metrics import ServiceMetrics
from h1004.runtime import QwenRuntime
from h1004.scheduler import DistributedExecutor, InferenceScheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal scheduler benchmark")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--prompt_file", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--output", type=str, required=True)
    return parser.parse_args()


def load_prompts(path: str) -> list[str]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(obj["prompt"] if isinstance(obj, dict) and "prompt" in obj else str(obj))
    return prompts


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
        prompts = load_prompts(args.prompt_file)
        handles = []
        t0 = time.perf_counter()
        for prompt in prompts:
            handles.append(
                scheduler.submit(
                    prompt=prompt,
                    system_prompt=None,
                    max_new_tokens=args.max_new_tokens,
                    stream=False,
                    use_chat_template=True,
                    stop_token_ids=set(),
                )
            )
        results = [handle.wait(cfg.scheduler.request_timeout_sec) for handle in handles]
        wall = time.perf_counter() - t0
        completion_tokens = sum(item["usage"]["completion_tokens"] for item in results)
        ttfts = [item["metrics"]["ttft_ms"] for item in results]
        prefill_times = [item["metrics"].get("prefill_ms", 0.0) for item in results]
        decode_times = [item["metrics"].get("decode_ms", 0.0) for item in results]
        payload = {
            "num_prompts": len(results),
            "wall_time_sec": round(wall, 2),
            "overall_tps": round(completion_tokens / max(wall, 1e-6), 2),
            "avg_ttft_ms": round(statistics.fmean(ttfts), 2) if ttfts else 0.0,
            "p95_ttft_ms": round(sorted(ttfts)[max(int(len(ttfts) * 0.95) - 1, 0)], 2) if ttfts else 0.0,
            "avg_prefill_ms": round(statistics.fmean(prefill_times), 2) if prefill_times else 0.0,
            "avg_decode_ms": round(statistics.fmean(decode_times), 2) if decode_times else 0.0,
            "results": results,
        }
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if scheduler is not None:
            scheduler.shutdown()
        if executor is not None and parallel_ctx is not None and parallel_ctx.is_rank0:
            executor.stop_workers()
        if parallel_ctx is not None:
            parallel_ctx.destroy()


if __name__ == "__main__":
    main()
