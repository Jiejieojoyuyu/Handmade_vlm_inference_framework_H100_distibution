#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional, Sequence

import numpy as np
import torch

from attention import install_paged_attention
from backend_router import detect_model_route
from config import (
    BLOCK_SIZE,
    DEVICE,
    KV_BUDGET,
    KV_COMPRESS_ENABLE,
    KV_MAX_LEN,
    KV_RECENT_SIZE,
    KV_SINK_SIZE,
    MAX_NEW_TOKENS,
)
from inference import _build_decode_metadata
from kv_cache import SequenceState
from model_utils import (
    build_paged_context,
    install_fused_decode_ops,
    install_torch_compile_ffn,
    load_model,
)
from token_cache import HFTokenCache, HFTokenCacheEntry


DEFAULT_PROMPT_FILE = Path(__file__).parent / "prompts.jsonl"


@dataclass
class SimpleDynamicRequest:
    request_id: int
    prompt: str
    max_new_tokens: int
    enqueue_time: float
    seq_state: SequenceState
    token_cache_entry: Optional[HFTokenCacheEntry] = None
    prompt_tokens: int = 0
    generated_ids: list[int] = field(default_factory=list)
    next_input_token: Optional[int] = None
    admit_time: Optional[float] = None
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    released: bool = False

    @property
    def output_tokens(self) -> int:
        return len(self.generated_ids)

    @property
    def finished(self) -> bool:
        return self.finish_time is not None

    def mark_finished(self, ts: float):
        if self.finish_time is None:
            self.finish_time = ts

    def release(self):
        if not self.released:
            self.seq_state.release()
            self.released = True


def load_prompts(prompt_file: str, num_prompts: int | None = None) -> list[str]:
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompts.append(item["prompt"] if isinstance(item, dict) else item)
            if num_prompts is not None and len(prompts) >= num_prompts:
                break
    print(f"[INFO] 已加载 {len(prompts)} 条 prompt（来自 {prompt_file}）")
    return prompts


def _eos_token_ids(tokenizer) -> set[int]:
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return set(eos_token_id)


class SimpleDynamicBatchEngine:
    def __init__(
        self,
        model_path: str,
        max_batch_size: int = 8,
        max_batch_prefill_tokens: int = 0,
        max_new_tokens: int = MAX_NEW_TOKENS,
        num_blocks: int = 4096,
        model_format: str = "hf_dir",
        quantization: str | None = None,
        fuse_decode: bool = True,
        flash_prefill: bool = False,
        kv_compress: bool = False,
        kv_max_len: int = KV_MAX_LEN,
        kv_budget: int = KV_BUDGET,
        kv_sink_size: int = KV_SINK_SIZE,
        kv_recent_size: int = KV_RECENT_SIZE,
        compile_ffn: bool = False,
        token_cache_size: int = 2048,
        print_request_metrics: bool = True,
    ):
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_batch_prefill_tokens = max(0, int(max_batch_prefill_tokens))
        self.max_new_tokens = max_new_tokens
        self.num_blocks = num_blocks
        self.model_format = model_format
        self.fuse_decode = bool(fuse_decode)
        self.flash_prefill = bool(flash_prefill)
        self.kv_compress = bool(kv_compress)
        self.kv_max_len = kv_max_len
        self.kv_budget = kv_budget
        self.kv_sink_size = kv_sink_size
        self.kv_recent_size = kv_recent_size
        self.print_request_metrics = bool(print_request_metrics)

        self.tokenizer, self.model = load_model(model_path, quantization=quantization)
        self.token_cache = HFTokenCache(self.tokenizer, max_entries=token_cache_size)
        self.ctx = build_paged_context(
            self.model,
            num_blocks=num_blocks,
            kv_compress_enable=self.kv_compress,
            kv_max_len=self.kv_max_len,
            kv_budget=self.kv_budget,
            kv_sink_size=self.kv_sink_size,
            kv_recent_size=self.kv_recent_size,
        )
        install_paged_attention(
            self.model,
            self.ctx,
            fuse_kv=self.fuse_decode,
            fuse_qkv=self.fuse_decode,
            flash_prefill=self.flash_prefill,
        )
        install_fused_decode_ops(self.model, self.ctx, enabled=self.fuse_decode)
        install_torch_compile_ffn(
            self.model,
            ctx=self.ctx,
            enabled=compile_ffn,
            decode_only=True,
        )
        self.eos_token_ids = _eos_token_ids(self.tokenizer)
        self._reset_phase_stats()

    def run_prompts(self, prompts: Sequence[str]) -> tuple[list[dict], dict]:
        self._reset_phase_stats()
        active: list[SimpleDynamicRequest] = []
        completed: list[SimpleDynamicRequest] = []
        total_prompts = len(prompts)
        completed_count = 0
        cumulative_output_tokens = 0

        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize()
        pending = self._build_pending_requests(prompts)
        wall_start = time.perf_counter()
        for req in pending:
            req.enqueue_time = wall_start

        while pending or active:
            active, completed_count = self._collect_active(
                active,
                completed,
                completed_count=completed_count,
                cumulative_output_tokens=cumulative_output_tokens,
                total_prompts=total_prompts,
                run_start_time=wall_start,
            )
            cumulative_output_tokens = sum(req.output_tokens for req in completed)
            if not pending and not active:
                break

            remaining_slots = max(self.max_batch_size - len(active), 0)
            if remaining_slots > 0 and pending:
                admitted = self._admit_pending(pending, remaining_slots)
                if admitted:
                    active.extend(admitted)
                    self._prefill_batch(admitted)
                    active, completed_count = self._collect_active(
                        active,
                        completed,
                        completed_count=completed_count,
                        cumulative_output_tokens=cumulative_output_tokens,
                        total_prompts=total_prompts,
                        run_start_time=wall_start,
                    )
                    cumulative_output_tokens = sum(req.output_tokens for req in completed)

            decode_requests = [req for req in active if not req.finished and req.next_input_token is not None]
            if decode_requests:
                self._decode_step(decode_requests)
                active, completed_count = self._collect_active(
                    active,
                    completed,
                    completed_count=completed_count,
                    cumulative_output_tokens=cumulative_output_tokens,
                    total_prompts=total_prompts,
                    run_start_time=wall_start,
                )
                cumulative_output_tokens = sum(req.output_tokens for req in completed)

        torch.cuda.synchronize()
        wall_time_sec = time.perf_counter() - wall_start
        completed.sort(key=lambda req: req.request_id)
        results = [self._request_to_result(req) for req in completed]
        summary = self._build_summary(results, wall_time_sec)
        return results, summary

    def close(self):
        for state in self.ctx.seq_states:
            state.release()
        self.ctx.seq_states = []

    def _build_pending_requests(
        self,
        prompts: Sequence[str],
    ) -> Deque[SimpleDynamicRequest]:
        pending: Deque[SimpleDynamicRequest] = deque()
        for request_id, prompt in enumerate(prompts):
            token_cache_entry = self.token_cache.encode_prompt(prompt)
            pending.append(
                SimpleDynamicRequest(
                    request_id=request_id,
                    prompt=prompt,
                    max_new_tokens=self.max_new_tokens,
                    enqueue_time=0.0,
                    seq_state=SequenceState(
                        self.ctx.allocator,
                        self.ctx.kv_pool.block_size,
                    ),
                    token_cache_entry=token_cache_entry,
                    prompt_tokens=token_cache_entry.prompt_tokens,
                )
            )
        return pending

    def _ensure_tokenized(self, req: SimpleDynamicRequest):
        if req.token_cache_entry is not None:
            return
        req.token_cache_entry = self.token_cache.encode_prompt(req.prompt)
        req.prompt_tokens = req.token_cache_entry.prompt_tokens

    def infer_auto_batch_size(self, prompts: Sequence[str]) -> dict:
        if not prompts:
            return {
                "prompt_p50_tokens": 0,
                "prompt_p95_tokens": 0,
                "estimated_seq_len": self.max_new_tokens,
                "blocks_per_request": max(1, (self.max_new_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE),
                "kv_limit": self.num_blocks,
                "prefill_limit": None,
                "chosen_batch_size": 1,
            }

        sample_size = min(len(prompts), 128)
        prompt_lens = []
        for prompt in prompts[:sample_size]:
            entry = self.token_cache.encode_prompt(prompt)
            prompt_lens.append(entry.prompt_tokens)

        prompt_p50 = int(np.percentile(prompt_lens, 50))
        prompt_p95 = int(np.percentile(prompt_lens, 95))
        estimated_seq_len = prompt_p95 + self.max_new_tokens
        if self.kv_compress:
            estimated_seq_len = min(estimated_seq_len, max(prompt_p95, self.kv_budget))
        blocks_per_request = max(1, (estimated_seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE)
        kv_limit = max(1, self.num_blocks // blocks_per_request)
        prefill_limit = None
        if self.max_batch_prefill_tokens > 0:
            prefill_limit = max(1, self.max_batch_prefill_tokens // max(prompt_p95, 1))
        chosen_batch_size = kv_limit if prefill_limit is None else min(kv_limit, prefill_limit)
        chosen_batch_size = max(1, chosen_batch_size)
        return {
            "prompt_p50_tokens": prompt_p50,
            "prompt_p95_tokens": prompt_p95,
            "estimated_seq_len": estimated_seq_len,
            "blocks_per_request": blocks_per_request,
            "kv_limit": kv_limit,
            "prefill_limit": prefill_limit,
            "chosen_batch_size": chosen_batch_size,
        }

    def probe_auto_batch_size(self, prompts: Sequence[str], user_cap: int | None = None) -> dict:
        estimate = self.infer_auto_batch_size(prompts)
        upper_bound = estimate["chosen_batch_size"]
        if user_cap is not None and user_cap > 0:
            upper_bound = min(upper_bound, user_cap)
        upper_bound = max(1, min(upper_bound, max(len(prompts), 1), 256))

        sample_size = min(len(prompts), 64)
        sample_entries = [self.token_cache.encode_prompt(prompt) for prompt in prompts[:sample_size]]
        sample_entries.sort(key=lambda entry: entry.prompt_tokens, reverse=True)
        if not sample_entries:
            estimate["probed_batch_size"] = 1
            return estimate

        def _entries_for_batch(batch_size: int) -> list[HFTokenCacheEntry]:
            return [sample_entries[idx % len(sample_entries)] for idx in range(batch_size)]

        def _can_run(batch_size: int) -> bool:
            entries = _entries_for_batch(batch_size)
            seq_states = [
                SequenceState(self.ctx.allocator, self.ctx.kv_pool.block_size)
                for _ in range(batch_size)
            ]
            try:
                prompt_lens = [entry.prompt_tokens for entry in entries]
                for state, prompt_len in zip(seq_states, prompt_lens):
                    state.ensure_blocks_for(prompt_len)

                inputs, prompt_lens = self.token_cache.build_batch(entries, device=DEVICE)
                self.ctx.seq_states = seq_states
                self.ctx.prompt_lens = prompt_lens
                self.ctx.is_prefill = True
                self.ctx.decode_block_table = None
                self.ctx.decode_seq_lens = None
                self.ctx.seq_modes = []
                self.ctx.seq_decode_query_pos = []

                with torch.inference_mode():
                    outputs = self.model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        use_cache=False,
                    )

                next_tokens = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

                for state, prompt_len in zip(seq_states, prompt_lens):
                    state.seq_len = prompt_len
                    state.ensure_blocks_for(prompt_len + 1)

                self.ctx.is_prefill = False
                self.ctx.prompt_lens = prompt_lens
                (
                    self.ctx.decode_block_table,
                    self.ctx.decode_seq_lens,
                    position_ids,
                    self.ctx.decode_phys_blocks,
                    self.ctx.decode_slot_offsets,
                ) = _build_decode_metadata(self.ctx)
                with torch.inference_mode():
                    self.model(
                        input_ids=next_tokens,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                torch.cuda.synchronize()
                return True
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" not in msg and "kv cache oom" not in msg:
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return False
            finally:
                for state in seq_states:
                    state.release()
                self.ctx.seq_states = []
                self.ctx.prompt_lens = []
                self.ctx.decode_block_table = None
                self.ctx.decode_seq_lens = None
                self.ctx.decode_phys_blocks = None
                self.ctx.decode_slot_offsets = None
                self.ctx.seq_modes = []
                self.ctx.seq_decode_query_pos = []

        lo = 1
        hi = upper_bound
        best = 1

        probe = 1
        while probe <= hi:
            if _can_run(probe):
                best = probe
                probe *= 2
            else:
                hi = probe - 1
                break

        lo = best + 1
        hi = min(hi, upper_bound)
        while lo <= hi:
            mid = (lo + hi) // 2
            if _can_run(mid):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        estimate["probed_batch_size"] = best
        return estimate

    def _reset_phase_stats(self):
        self._prefill_events: list[tuple[torch.cuda.Event, torch.cuda.Event, int]] = []
        self._decode_events: list[tuple[torch.cuda.Event, torch.cuda.Event, int]] = []
        self._model_batch_sizes: list[int] = []

    def _admit_pending(
        self,
        pending: Deque[SimpleDynamicRequest],
        remaining_slots: int,
    ) -> list[SimpleDynamicRequest]:
        if remaining_slots <= 0 or not pending:
            return []

        admitted: list[SimpleDynamicRequest] = []
        total_prefill_tokens = 0

        while pending and len(admitted) < remaining_slots:
            candidate = pending[0]
            self._ensure_tokenized(candidate)

            over_budget = (
                self.max_batch_prefill_tokens > 0
                and total_prefill_tokens + candidate.prompt_tokens > self.max_batch_prefill_tokens
            )
            if over_budget and admitted:
                break

            pending.popleft()
            admitted.append(candidate)
            total_prefill_tokens += candidate.prompt_tokens

            if over_budget:
                break

        admit_time = time.perf_counter()
        for req in admitted:
            req.admit_time = admit_time
        return admitted

    def _collect_active(
        self,
        active: Sequence[SimpleDynamicRequest],
        completed: list[SimpleDynamicRequest],
        *,
        completed_count: int,
        cumulative_output_tokens: int,
        total_prompts: int,
        run_start_time: float,
    ) -> tuple[list[SimpleDynamicRequest], int]:
        still_active = []
        for req in active:
            if req.finished:
                result = self._request_to_result(req)
                completed.append(req)
                completed_count += 1
                cumulative_output_tokens += result["output_tokens"]
                if self.print_request_metrics:
                    elapsed_sec = max(req.finish_time - run_start_time, 1e-9)
                    cumulative_throughput_tps = cumulative_output_tokens / elapsed_sec
                    print(
                        self._format_request_metrics_line(
                            result,
                            completed_count=completed_count,
                            cumulative_throughput_tps=cumulative_throughput_tps,
                            total_prompts=total_prompts,
                        )
                    )
            else:
                still_active.append(req)
        return still_active, completed_count

    def _prefill_batch(self, requests: Sequence[SimpleDynamicRequest]):
        self._model_batch_sizes.append(len(requests))
        entries = []
        prompt_lens = []
        for req in requests:
            self._ensure_tokenized(req)
            req.seq_state.ensure_blocks_for(req.prompt_tokens)
            entries.append(req.token_cache_entry)
            prompt_lens.append(req.prompt_tokens)

        inputs, prompt_lens = self.token_cache.build_batch(entries, device=DEVICE)

        self.ctx.seq_states = [req.seq_state for req in requests]
        self.ctx.prompt_lens = prompt_lens
        self.ctx.is_prefill = True
        self.ctx.decode_block_table = None
        self.ctx.decode_seq_lens = None
        self.ctx.decode_phys_blocks = None
        self.ctx.decode_slot_offsets = None
        self.ctx.seq_modes = []
        self.ctx.seq_decode_query_pos = []

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.inference_mode():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
        end_event.record()
        self._prefill_events.append((start_event, end_event, int(sum(prompt_lens))))

        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)
        now = time.perf_counter()

        for req, prompt_len, token in zip(requests, prompt_lens, next_tokens):
            token_id = int(token.item())
            req.seq_state.seq_len = prompt_len
            req.generated_ids.append(token_id)
            req.first_token_time = now
            if self._should_finish(req, token_id):
                req.mark_finished(now)
                req.release()
                req.next_input_token = None
            else:
                req.next_input_token = token_id

    def _decode_step(self, requests: Sequence[SimpleDynamicRequest]):
        self._model_batch_sizes.append(len(requests))
        for req in requests:
            req.seq_state.ensure_blocks_for(req.seq_state.seq_len + 1)

        self.ctx.seq_states = [req.seq_state for req in requests]
        self.ctx.prompt_lens = [req.prompt_tokens for req in requests]
        self.ctx.is_prefill = False
        self.ctx.seq_modes = []
        self.ctx.seq_decode_query_pos = []

        input_ids = torch.tensor(
            [[int(req.next_input_token)] for req in requests],
            dtype=torch.long,
            device=DEVICE,
        )
        (
            self.ctx.decode_block_table,
            self.ctx.decode_seq_lens,
            position_ids,
            self.ctx.decode_phys_blocks,
            self.ctx.decode_slot_offsets,
        ) = _build_decode_metadata(self.ctx)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
            )
        end_event.record()
        self._decode_events.append((start_event, end_event, len(requests)))

        self.ctx.decode_block_table = None
        self.ctx.decode_seq_lens = None
        self.ctx.decode_phys_blocks = None
        self.ctx.decode_slot_offsets = None
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)
        now = time.perf_counter()

        for req, token in zip(requests, next_tokens):
            token_id = int(token.item())
            req.seq_state.seq_len += 1
            req.generated_ids.append(token_id)
            if self._should_finish(req, token_id):
                req.mark_finished(now)
                req.release()
                req.next_input_token = None
            else:
                req.next_input_token = token_id

    def _should_finish(self, req: SimpleDynamicRequest, token_id: int) -> bool:
        return req.output_tokens >= req.max_new_tokens or token_id in self.eos_token_ids

    def _request_to_result(self, req: SimpleDynamicRequest) -> dict:
        total_latency_ms = (req.finish_time - req.enqueue_time) * 1000
        ttft_ms = (req.first_token_time - req.enqueue_time) * 1000
        queue_wait_ms = (req.admit_time - req.enqueue_time) * 1000 if req.admit_time is not None else 0.0
        service_latency_ms = (
            (req.finish_time - req.admit_time) * 1000
            if req.admit_time is not None
            else total_latency_ms
        )
        service_ttft_ms = (
            (req.first_token_time - req.admit_time) * 1000
            if req.admit_time is not None
            else ttft_ms
        )
        prefill_latency_ms = max(service_ttft_ms, 0.0)
        decode_latency_ms = max(service_latency_ms - service_ttft_ms, 0.0)
        decode_tokens = max(req.output_tokens - 1, 0)
        throughput_tps = req.output_tokens / (total_latency_ms / 1000) if total_latency_ms > 0 else 0.0
        service_output_tps = req.output_tokens / (service_latency_ms / 1000) if service_latency_ms > 0 else 0.0
        prefill_tps = req.prompt_tokens / (prefill_latency_ms / 1000) if prefill_latency_ms > 0 else 0.0
        decode_tps = (
            decode_tokens / (decode_latency_ms / 1000)
            if decode_latency_ms > 0 and decode_tokens > 0
            else 0.0
        )
        effective_service_tps = (
            (req.prompt_tokens + req.output_tokens) / (service_latency_ms / 1000)
            if service_latency_ms > 0
            else 0.0
        )
        return {
            "request_id": req.request_id,
            "prompt": req.prompt,
            "output": self.tokenizer.decode(req.generated_ids, skip_special_tokens=True),
            "input_tokens": req.prompt_tokens,
            "output_tokens": req.output_tokens,
            "queue_wait_ms": round(queue_wait_ms, 2),
            "service_latency_ms": round(service_latency_ms, 2),
            "service_ttft_ms": round(service_ttft_ms, 2),
            "prefill_latency_ms": round(prefill_latency_ms, 2),
            "decode_latency_ms": round(decode_latency_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "decode_tokens": decode_tokens,
            "prefill_tps": round(prefill_tps, 2),
            "decode_tps": round(decode_tps, 2),
            "throughput_tps": round(throughput_tps, 2),
            "service_output_tps": round(service_output_tps, 2),
            "effective_service_tps": round(effective_service_tps, 2),
            "backend": "hf",
            "model_format": self.model_format,
        }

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
            f"service_out={result['service_output_tps']:6.1f} token/s  "
            f"output={result['output_tokens']:4d} tokens"
        )

    def _build_summary(self, results: Sequence[dict], wall_time_sec: float) -> dict:
        total_output_tokens = sum(item["output_tokens"] for item in results)
        total_input_tokens = sum(item["input_tokens"] for item in results)
        total_decode_tokens = sum(item["decode_tokens"] for item in results)
        latencies = [item["total_latency_ms"] for item in results]
        service_latencies = [item["service_latency_ms"] for item in results]
        ttfts = [item["ttft_ms"] for item in results]
        service_ttfts = [item["service_ttft_ms"] for item in results]
        queue_waits = [item["queue_wait_ms"] for item in results]
        prefill_compute_ms = sum(start.elapsed_time(end) for start, end, _ in self._prefill_events)
        decode_compute_ms = sum(start.elapsed_time(end) for start, end, _ in self._decode_events)
        prefill_compute_tokens = sum(tokens for _, _, tokens in self._prefill_events)
        decode_compute_tokens = sum(tokens for _, _, tokens in self._decode_events)

        summary = {
            "total_prompts": len(results),
            "total_output_tokens": total_output_tokens,
            "total_input_tokens": total_input_tokens,
            "wall_time_sec": round(wall_time_sec, 2),
            "max_new_tokens_cfg": self.max_new_tokens,
            "max_batch_size": self.max_batch_size,
            "max_batch_prefill_tokens": self.max_batch_prefill_tokens,
            "overall_throughput_tps": round(total_output_tokens / wall_time_sec, 2) if wall_time_sec > 0 else 0.0,
            "overall_effective_tps": round((total_input_tokens + total_output_tokens) / wall_time_sec, 2)
            if wall_time_sec > 0
            else 0.0,
            "overall_prefill_tps": round(prefill_compute_tokens / (prefill_compute_ms / 1000), 2)
            if prefill_compute_ms > 0
            else 0.0,
            "overall_decode_tps": round(decode_compute_tokens / (decode_compute_ms / 1000), 2)
            if decode_compute_ms > 0 and decode_compute_tokens > 0
            else 0.0,
            "prefill_compute_ms": round(prefill_compute_ms, 2),
            "decode_compute_ms": round(decode_compute_ms, 2),
            "avg_model_batch": round(float(np.mean(self._model_batch_sizes)), 2)
            if self._model_batch_sizes
            else 0.0,
            "peak_model_batch": max(self._model_batch_sizes) if self._model_batch_sizes else 0,
            "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
            "avg_service_latency_ms": round(float(np.mean(service_latencies)), 2) if service_latencies else 0.0,
            "p95_service_latency_ms": round(float(np.percentile(service_latencies, 95)), 2)
            if service_latencies
            else 0.0,
            "avg_ttft_ms": round(float(np.mean(ttfts)), 2) if ttfts else 0.0,
            "p95_ttft_ms": round(float(np.percentile(ttfts, 95)), 2) if ttfts else 0.0,
            "avg_service_ttft_ms": round(float(np.mean(service_ttfts)), 2) if service_ttfts else 0.0,
            "p95_service_ttft_ms": round(float(np.percentile(service_ttfts, 95)), 2)
            if service_ttfts
            else 0.0,
            "avg_queue_wait_ms": round(float(np.mean(queue_waits)), 2) if queue_waits else 0.0,
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 3),
            "free_physical_blocks": self.ctx.allocator.num_free,
            "backend": "hf",
            "model_format": self.model_format,
            "dynamic_mode": "simple_full_prefill",
            "fuse_decode": self.fuse_decode,
            "flash_prefill": self.flash_prefill,
            "kv_compress": self.kv_compress,
            "kv_max_len": self.kv_max_len,
            "kv_budget": self.kv_budget,
            "num_blocks": self.num_blocks,
        }
        summary.update(self.token_cache.stats())
        return summary


def print_summary(summary: dict):
    print("\n" + "=" * 72)
    print(" 简化版 Dynamic Batch Benchmark 汇总")
    print("=" * 72)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("=" * 72)


def parse_args():
    parser = argparse.ArgumentParser(description="简化版 Dynamic Batch Benchmark（整段 prefill + batched decode）")
    parser.add_argument("--model_path", type=str, required=True, help="模型本地路径")
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(DEFAULT_PROMPT_FILE),
        help="prompt 文件路径（默认：prompts.jsonl）",
    )
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=None,
        help="仅取前 N 条 prompt，便于做本地 smoke test",
    )
    parser.add_argument("--max_new_tokens", type=int, default=64, help="最大生成 token 数")
    parser.add_argument(
        "--warmup_prompts",
        type=int,
        default=1,
        help="正式测量前先用前 N 条 prompt 预热一次（默认 1，不计入结果）",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        default=0,
        help="最大动态 batch 大小；默认 0，自动推断",
    )
    parser.add_argument(
        "--auto_batch_size",
        action="store_true",
        help="根据 prompt 长度、max_new_tokens 和 KV blocks 自动推断 batch 大小",
    )
    parser.add_argument(
        "--max_batch_prefill_tokens",
        type=int,
        default=0,
        help="单次准入的 prompt token 总预算；0 表示不限制",
    )
    parser.add_argument("--num_blocks", type=int, default=4096, help="Paged KV 物理块总数")
    parser.add_argument("--token_cache_size", type=int, default=2048, help="Token 缓存最大条目数")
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
        "--disable_fuse_decode",
        action="store_true",
        help="关闭 decode 阶段算子融合（默认开启）",
    )
    parser.add_argument(
        "--flash_prefill",
        action="store_true",
        help="启用 Triton flash prefill；短 prompt 场景通常不建议开启",
    )
    parser.add_argument(
        "--disable_flash_prefill",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--kv_compress",
        action="store_true",
        default=KV_COMPRESS_ENABLE,
        help="启用 KV 压缩，降低长输出 decode 的 KV 成本",
    )
    parser.add_argument("--kv_max_len", type=int, default=KV_MAX_LEN, help="KV 压缩触发阈值（token）")
    parser.add_argument("--kv_budget", type=int, default=KV_BUDGET, help="KV 压缩后保留预算（token）")
    parser.add_argument("--kv_sink_size", type=int, default=KV_SINK_SIZE, help="KV 压缩保留的前缀 sink token 数")
    parser.add_argument("--kv_recent_size", type=int, default=KV_RECENT_SIZE, help="KV 压缩保留的最近 token 数")
    parser.add_argument(
        "--output",
        type=str,
        default="results_simple_dynamic_batch.json",
        help="结果保存路径（JSON）",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prompts = load_prompts(args.prompt_file, num_prompts=args.num_prompts)
    route = detect_model_route(args.model_path)
    if route.backend != "hf":
        raise NotImplementedError("simple_dynamic_batch_benchmark.py 当前仅支持 HF 模型目录/权重")

    engine = SimpleDynamicBatchEngine(
        model_path=args.model_path,
        max_batch_size=args.max_batch_size,
        max_batch_prefill_tokens=args.max_batch_prefill_tokens,
        max_new_tokens=args.max_new_tokens,
        num_blocks=args.num_blocks,
        model_format=route.model_format,
        quantization=args.quantization,
        fuse_decode=not args.disable_fuse_decode,
        flash_prefill=args.flash_prefill and not args.disable_flash_prefill,
        kv_compress=args.kv_compress,
        kv_max_len=args.kv_max_len,
        kv_budget=args.kv_budget,
        kv_sink_size=args.kv_sink_size,
        kv_recent_size=args.kv_recent_size,
        compile_ffn=args.compile_ffn,
        token_cache_size=args.token_cache_size,
        print_request_metrics=True,
    )

    if args.auto_batch_size or args.max_batch_size <= 0:
        batch_info = engine.probe_auto_batch_size(prompts, user_cap=None if args.max_batch_size <= 0 else args.max_batch_size)
        engine.max_batch_size = batch_info["probed_batch_size"]
        prefill_limit_str = (
            "unlimited"
            if batch_info["prefill_limit"] is None
            else str(batch_info["prefill_limit"])
        )
        print(
            "[INFO] Auto batch size | "
            f"prompt_p50={batch_info['prompt_p50_tokens']}  "
            f"prompt_p95={batch_info['prompt_p95_tokens']}  "
            f"estimated_seq_len={batch_info['estimated_seq_len']}  "
            f"blocks_per_request={batch_info['blocks_per_request']}  "
            f"kv_limit={batch_info['kv_limit']}  "
            f"prefill_limit={prefill_limit_str}  "
            f"heuristic_batch_size={batch_info['chosen_batch_size']}  "
            f"probed_batch_size={engine.max_batch_size}"
        )
    else:
        print(
            "[INFO] Batch config | "
            f"max_batch_size={engine.max_batch_size}  "
            f"max_batch_prefill_tokens={engine.max_batch_prefill_tokens}  "
            f"fuse_decode={engine.fuse_decode}  "
            f"flash_prefill={engine.flash_prefill}  "
            f"kv_compress={engine.kv_compress}  "
            f"compile_ffn={args.compile_ffn}"
        )

    try:
        if args.warmup_prompts > 0:
            warmup_count = min(args.warmup_prompts, len(prompts))
            warmup_prompts = prompts[:warmup_count]
            print(f"[INFO] Warmup | prompts={warmup_count}")
            original_print_flag = engine.print_request_metrics
            engine.print_request_metrics = False
            try:
                engine.run_prompts(warmup_prompts)
            finally:
                engine.print_request_metrics = original_print_flag
            engine._reset_phase_stats()
            if hasattr(engine.token_cache, "reset_stats"):
                engine.token_cache.reset_stats()

        results, summary = engine.run_prompts(prompts)
    finally:
        engine.close()

    print_summary(summary)

    payload = {"summary": summary, "results": results}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 结果已保存至: {args.output}")


if __name__ == "__main__":
    main()
