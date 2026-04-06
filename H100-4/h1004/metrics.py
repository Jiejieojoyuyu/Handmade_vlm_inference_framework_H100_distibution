from __future__ import annotations

from dataclasses import dataclass, field

import torch

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

    HAS_PROM = True
except Exception:  # pragma: no cover - optional import
    CONTENT_TYPE_LATEST = "text/plain; charset=utf-8"
    Counter = Gauge = Histogram = None
    generate_latest = None
    HAS_PROM = False


class ServiceMetrics:
    def __init__(self) -> None:
        if HAS_PROM:
            self.requests_total = Counter("h1004_requests_total", "Total generation requests", ["status"])
            self.queue_size = Gauge("h1004_queue_size", "Pending request queue size")
            self.active_requests = Gauge("h1004_active_requests", "Active requests")
            self.ttft_ms = Histogram("h1004_ttft_ms", "Time to first token in milliseconds")
            self.service_latency_ms = Histogram("h1004_service_latency_ms", "Service latency in milliseconds")
            self.kv_compress_events = Counter("h1004_kv_compress_events_total", "KV compression events")
            self.kv_tokens_saved = Counter("h1004_kv_tokens_saved_total", "KV tokens saved by compression")
        else:
            self.requests_total = None
            self.queue_size = None
            self.active_requests = None
            self.ttft_ms = None
            self.service_latency_ms = None
            self.kv_compress_events = None
            self.kv_tokens_saved = None

    def inc_request(self, status: str) -> None:
        if HAS_PROM:
            self.requests_total.labels(status=status).inc()

    def set_queue(self, size: int) -> None:
        if HAS_PROM:
            self.queue_size.set(size)

    def set_active(self, size: int) -> None:
        if HAS_PROM:
            self.active_requests.set(size)

    def observe_ttft(self, value_ms: float) -> None:
        if HAS_PROM:
            self.ttft_ms.observe(value_ms)

    def observe_latency(self, value_ms: float) -> None:
        if HAS_PROM:
            self.service_latency_ms.observe(value_ms)

    def inc_kv_events(self, count: int = 1) -> None:
        if HAS_PROM:
            self.kv_compress_events.inc(count)

    def inc_kv_saved(self, tokens: int) -> None:
        if HAS_PROM:
            self.kv_tokens_saved.inc(tokens)

    def render(self) -> tuple[bytes, str]:
        if HAS_PROM:
            return generate_latest(), CONTENT_TYPE_LATEST
        return b"# prometheus_client is unavailable\n", CONTENT_TYPE_LATEST


@dataclass(slots=True)
class RuntimeProfiler:
    device: torch.device
    totals_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for key in (
            "prefill_ms",
            "decode_ms",
            "expert_dispatch_ms",
            "ep_comm_ms",
            "scheduler_cmd_ms",
        ):
            self.totals_ms.setdefault(key, 0.0)

    def reset(self) -> None:
        for key in self.totals_ms:
            self.totals_ms[key] = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def add(self, name: str, value_ms: float) -> None:
        self.totals_ms[name] = self.totals_ms.get(name, 0.0) + float(value_ms)

    def snapshot(self) -> dict[str, float]:
        snap = dict(self.totals_ms)
        snap["peak_cuda_mem_gb"] = self.peak_cuda_mem_gb
        return snap

    def delta(self, before: dict[str, float], after: dict[str, float] | None = None) -> dict[str, float]:
        current = self.snapshot() if after is None else after
        keys = set(before) | set(current)
        return {key: current.get(key, 0.0) - before.get(key, 0.0) for key in keys}

    @property
    def peak_cuda_mem_gb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
