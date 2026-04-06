#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline generation via scheduler")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--prompt", type=str, nargs="*", default=[])
    parser.add_argument("--prompt_file", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def load_prompts(path: str) -> list[str]:
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                prompts.append(line)
                continue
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

        metrics = ServiceMetrics()
        scheduler = InferenceScheduler(runtime=runtime, executor=executor, config=cfg.scheduler, metrics=metrics)
        prompts = args.prompt or (load_prompts(args.prompt_file) if args.prompt_file else [])
        if not prompts:
            prompts = ["请简要解释一下什么是分页注意力。"]
        results = []
        for prompt in prompts:
            handle = scheduler.submit(
                prompt=prompt,
                system_prompt=None,
                max_new_tokens=args.max_new_tokens,
                stream=False,
                use_chat_template=True,
                stop_token_ids=set(),
            )
            results.append(handle.wait(cfg.scheduler.request_timeout_sec))

        text = json.dumps(results, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            print(text)
    finally:
        if scheduler is not None:
            scheduler.shutdown()
        if executor is not None and parallel_ctx is not None and parallel_ctx.is_rank0:
            executor.stop_workers()
        if parallel_ctx is not None:
            parallel_ctx.destroy()


if __name__ == "__main__":
    main()
