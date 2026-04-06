#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

import numpy as np

from .config import MAX_NEW_TOKENS
from .gguf_backend import GGUFBackend


@dataclass
class GGUFDynamicRequest:
    request_id: int
    prompt: str
    enqueue_time: float


class GGUFDynamicBatchEngine:
    def __init__(
        self,
        model_path: str,
        max_batch_size: int = 8,
        max_batch_prefill_tokens: int = 4096,
        max_new_tokens: int = MAX_NEW_TOKENS,
        num_blocks: int = 4096,
        enable_stream: bool = True,
        token_cache_size: int = 2048,
    ):
        self.max_batch_size = max_batch_size
        self.max_batch_prefill_tokens = max_batch_prefill_tokens
        self.max_new_tokens = max_new_tokens
        self.num_blocks = num_blocks
        self.enable_stream = enable_stream
        self.backend = GGUFBackend(model_path, token_cache_size=token_cache_size)

    def close(self):
        self.backend.close()

    def run_prompts(self, prompts: Sequence[str]) -> tuple[list[dict], dict]:
        pending = self._build_pending_requests(prompts)
        completed = []

        t_wall_start = time.perf_counter()
        if self.enable_stream:
            print("\n[动态流式输出]")

        while pending:
            req = pending.popleft()
            service_start = time.perf_counter()
            service = self.backend.generate_service_metrics(
                prompt=req.prompt,
                max_new_tokens=self.max_new_tokens,
                enable_stream=self.enable_stream,
                stream_label=f"[req{req.request_id}]",
            )

            queue_wait_ms = (service_start - req.enqueue_time) * 1000
            total_latency_ms = queue_wait_ms + service.service_latency_ms
            ttft_ms = queue_wait_ms + service.service_ttft_ms
            throughput_tps = service.output_tokens / (total_latency_ms / 1000) if total_latency_ms > 0 else 0.0

            completed.append(
                {
                    "request_id": req.request_id,
                    "prompt": req.prompt,
                    "output": service.output,
                    "input_tokens": service.input_tokens,
                    "output_tokens": service.output_tokens,
                    "queue_wait_ms": round(queue_wait_ms, 2),
                    "total_latency_ms": round(total_latency_ms, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "throughput_tps": round(throughput_tps, 2),
                    "backend": self.backend.backend,
                    "model_format": self.backend.model_format,
                }
            )

        wall_time_sec = time.perf_counter() - t_wall_start
        if self.enable_stream:
            print()

        summary = self._build_summary(completed, wall_time_sec)
        return completed, summary

    def _build_pending_requests(self, prompts: Sequence[str]) -> Deque[GGUFDynamicRequest]:
        now = time.perf_counter()
        pending = deque()
        for request_id, prompt in enumerate(prompts):
            pending.append(
                GGUFDynamicRequest(
                    request_id=request_id,
                    prompt=prompt,
                    enqueue_time=now,
                )
            )
        return pending

    def _build_summary(self, results: Sequence[dict], wall_time_sec: float) -> dict:
        latencies = [item["total_latency_ms"] for item in results]
        ttfts = [item["ttft_ms"] for item in results]
        queue_waits = [item["queue_wait_ms"] for item in results]
        total_output_tokens = sum(item["output_tokens"] for item in results)

        summary = {
            "total_prompts": len(results),
            "total_output_tokens": total_output_tokens,
            "wall_time_sec": round(wall_time_sec, 2),
            "max_batch_size": self.max_batch_size,
            "max_batch_prefill_tokens": self.max_batch_prefill_tokens,
            "overall_throughput_tps": round(total_output_tokens / wall_time_sec, 2) if wall_time_sec > 0 else 0.0,
            "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "avg_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
            "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
            "avg_queue_wait_ms": round(float(np.mean(queue_waits)), 2) if queue_waits else 0.0,
            "peak_gpu_mem_gb": self.backend.peak_gpu_mem_gb(),
            "free_physical_blocks": None,
            "backend": self.backend.backend,
            "model_format": self.backend.model_format,
            "dynamic_mode": "compat_sequential",
            "num_blocks": self.num_blocks,
        }
        summary.update(self.backend.token_cache_stats())
        return summary
