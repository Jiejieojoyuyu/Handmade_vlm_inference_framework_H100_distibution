#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Sequence

import numpy as np

from config import MAX_NEW_TOKENS
from gguf_backend import GGUFBackend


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
        print_request_metrics: bool = False,
    ):
        self.max_batch_size = max_batch_size
        self.max_batch_prefill_tokens = max_batch_prefill_tokens
        self.max_new_tokens = max_new_tokens
        self.num_blocks = num_blocks
        self.enable_stream = enable_stream
        self.print_request_metrics = bool(print_request_metrics)
        self.backend = GGUFBackend(model_path, token_cache_size=token_cache_size)

    def close(self):
        self.backend.close()

    def run_prompts(self, prompts: Sequence[str]) -> tuple[list[dict], dict]:
        pending = self._build_pending_requests(prompts)
        completed = []
        total_prompts = len(prompts)
        cumulative_output_tokens = 0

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
            prefill_latency_ms = max(service.service_ttft_ms, 0.0)
            decode_latency_ms = max(service.service_latency_ms - service.service_ttft_ms, 0.0)
            decode_tokens = max(service.output_tokens - 1, 0)
            throughput_tps = service.output_tokens / (total_latency_ms / 1000) if total_latency_ms > 0 else 0.0
            prefill_tps = service.input_tokens / (prefill_latency_ms / 1000) if prefill_latency_ms > 0 else 0.0
            decode_tps = (
                decode_tokens / (decode_latency_ms / 1000)
                if decode_latency_ms > 0 and decode_tokens > 0
                else 0.0
            )

            result = {
                "request_id": req.request_id,
                "prompt": req.prompt,
                "output": service.output,
                "input_tokens": service.input_tokens,
                "output_tokens": service.output_tokens,
                "queue_wait_ms": round(queue_wait_ms, 2),
                "service_latency_ms": round(service.service_latency_ms, 2),
                "service_ttft_ms": round(service.service_ttft_ms, 2),
                "prefill_latency_ms": round(prefill_latency_ms, 2),
                "decode_latency_ms": round(decode_latency_ms, 2),
                "total_latency_ms": round(total_latency_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "decode_tokens": decode_tokens,
                "prefill_tps": round(prefill_tps, 2),
                "decode_tps": round(decode_tps, 2),
                "throughput_tps": round(throughput_tps, 2),
                "backend": self.backend.backend,
                "model_format": self.backend.model_format,
            }
            completed.append(result)
            cumulative_output_tokens += result["output_tokens"]
            if self.print_request_metrics:
                elapsed_sec = max(time.perf_counter() - t_wall_start, 1e-9)
                cumulative_throughput_tps = cumulative_output_tokens / elapsed_sec
                print(
                    self._format_request_metrics_line(
                        result,
                        completed_count=len(completed),
                        cumulative_throughput_tps=cumulative_throughput_tps,
                        total_prompts=total_prompts,
                    )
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
        total_input_tokens = sum(item["input_tokens"] for item in results)
        total_decode_tokens = sum(item["decode_tokens"] for item in results)
        prefill_latencies = [item["prefill_latency_ms"] for item in results]
        decode_latencies = [item["decode_latency_ms"] for item in results]

        summary = {
            "total_prompts": len(results),
            "total_output_tokens": total_output_tokens,
            "wall_time_sec": round(wall_time_sec, 2),
            "max_batch_size": self.max_batch_size,
            "max_batch_prefill_tokens": self.max_batch_prefill_tokens,
            "overall_throughput_tps": round(total_output_tokens / wall_time_sec, 2) if wall_time_sec > 0 else 0.0,
            "overall_prefill_tps": round(total_input_tokens / (sum(prefill_latencies) / 1000), 2)
            if sum(prefill_latencies) > 0
            else 0.0,
            "overall_decode_tps": round(total_decode_tokens / (sum(decode_latencies) / 1000), 2)
            if sum(decode_latencies) > 0 and total_decode_tokens > 0
            else 0.0,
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

    @staticmethod
    def _format_request_metrics_line(
        result: dict,
        *,
        completed_count: int,
        cumulative_throughput_tps: float,
        total_prompts: int,
    ) -> str:
        return (
            f"  [{completed_count:3d}/{total_prompts}]  "
            f"req={result['request_id']:4d}  "
            f"queue={result['queue_wait_ms']:8.1f} ms  "
            f"latency={result['total_latency_ms']:8.1f} ms  "
            f"ttft={result['ttft_ms']:8.1f} ms  "
            f"prefill={result['prefill_tps']:6.1f} token/s  "
            f"decode={result['decode_tps']:6.1f} token/s  "
            f"throughput={cumulative_throughput_tps:6.1f} token/s  "
            f"output={result['output_tokens']:4d} tokens"
        )
