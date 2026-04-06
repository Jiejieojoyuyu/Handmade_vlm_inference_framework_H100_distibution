#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.config import load_app_config
from h1004.distributed import ParallelContext
from h1004.metrics import ServiceMetrics
from h1004.runtime import QwenRuntime
from h1004.scheduler import DistributedExecutor, InferenceScheduler
from h1004.service import build_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="H100-4 tensor-parallel Qwen service")
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app_config = load_app_config(args.config)
    parallel_ctx = None
    scheduler = None
    executor = None
    try:
        parallel_ctx = ParallelContext.from_config(app_config.distributed)
        runtime = QwenRuntime(app_config, parallel_ctx)
        executor = DistributedExecutor(runtime, parallel_ctx)

        if not parallel_ctx.is_rank0:
            executor.worker_loop()
            return

        metrics = ServiceMetrics()
        scheduler = InferenceScheduler(
            runtime=runtime,
            executor=executor,
            config=app_config.scheduler,
            metrics=metrics,
        )
        app = build_app(
            scheduler=scheduler,
            metrics=metrics,
            request_timeout_sec=app_config.scheduler.request_timeout_sec,
        )
        uvicorn.run(
            app,
            host=app_config.server.host,
            port=app_config.server.port,
            log_level=app_config.server.log_level,
        )
    finally:
        if scheduler is not None:
            scheduler.shutdown()
        if executor is not None and parallel_ctx is not None and parallel_ctx.is_rank0:
            executor.stop_workers()
        if parallel_ctx is not None:
            parallel_ctx.destroy()


if __name__ == "__main__":
    main()
