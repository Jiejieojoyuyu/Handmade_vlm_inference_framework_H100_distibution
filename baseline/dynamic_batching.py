#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Sequence

import numpy as np
import torch

from attention import install_paged_attention
from config import DEVICE, MAX_NEW_TOKENS
from inference import _build_decode_metadata
from kv_cache import SequenceState
from model_utils import build_paged_context, install_torch_compile_ffn, load_model
from token_cache import HFTokenCache, HFTokenCacheEntry


@dataclass
class DynamicRequest:
    request_id: int
    prompt: str
    max_new_tokens: int
    enqueue_time: float
    seq_state: SequenceState
    formatted_prompt: str = ""
    prompt_tokens: int = 0
    prefill_cursor: int = 0
    token_cache_entry: Optional[HFTokenCacheEntry] = None
    generated_ids: list[int] = field(default_factory=list)
    next_input_token: Optional[int] = None
    admit_time: Optional[float] = None
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    released: bool = False
    cornerparallel_index: int = -1

    @property
    def output_tokens(self) -> int:
        return len(self.generated_ids)

    @property
    def finished(self) -> bool:
        return self.finish_time is not None

    def mark_finished(self, ts: float):
        if self.finish_time is None:
            self.finish_time = ts

    @property
    def in_prefill_phase(self) -> bool:
        return self.prefill_cursor < self.prompt_tokens

    def release(self):
        if not self.released:
            self.seq_state.release()
            self.released = True


class DynamicBatchEngine:
    def __init__(
        self,
        model_path: str,
        max_batch_size: int = 8,
        max_batch_prefill_tokens: int = 4096,
        max_new_tokens: int = MAX_NEW_TOKENS,
        num_blocks: int = 4096,
        enable_stream: bool = True,
        model_format: str = "hf_dir",
        quantization: str = None,
        compile_ffn: bool = False,
        token_cache_size: int = 2048,
        enable_mixed_prefill_decode: bool = True,
        prefill_chunk_size: int = 0,
        print_request_metrics: bool = False,
        enable_cornerparallel_pipeline: bool = False,
        cornerparallel_window_k: int = 0,
        cornerparallel_prefill_per_step: int = 1,
        stream_parallel_attn: bool = False,
    ):
        self.max_batch_size = max_batch_size
        self.max_batch_prefill_tokens = max_batch_prefill_tokens
        self.max_new_tokens = max_new_tokens
        self.num_blocks = num_blocks
        self.enable_stream = enable_stream
        self.model_format = model_format
        self.token_cache_size = token_cache_size
        self.enable_mixed_prefill_decode = enable_mixed_prefill_decode
        self.prefill_chunk_size = max(0, int(prefill_chunk_size))
        self.print_request_metrics = bool(print_request_metrics)
        self.enable_cornerparallel_pipeline = bool(enable_cornerparallel_pipeline)
        self.cornerparallel_window_k = max(0, int(cornerparallel_window_k))
        self.cornerparallel_prefill_per_step = max(1, int(cornerparallel_prefill_per_step))
        self._cornerparallel_admit_counter = 0
        self.stream_parallel_attn = bool(stream_parallel_attn)

        self.tokenizer, self.model = load_model(model_path, quantization=quantization)
        self.token_cache = HFTokenCache(self.tokenizer, max_entries=token_cache_size)
        self.ctx = build_paged_context(self.model, num_blocks=num_blocks)
        install_paged_attention(self.model, self.ctx,
                                stream_parallel_attn=stream_parallel_attn)
        install_torch_compile_ffn(
            self.model,
            ctx=self.ctx,
            enabled=compile_ffn,
            decode_only=True,
        )

        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            self.eos_token_ids = set()
        elif isinstance(eos_token_id, int):
            self.eos_token_ids = {eos_token_id}
        else:
            self.eos_token_ids = set(eos_token_id)

    def run_prompts(self, prompts: Sequence[str]) -> tuple[list[dict], dict]:
        active: list[DynamicRequest] = []
        completed: list[DynamicRequest] = []
        total_prompts = len(prompts)
        completed_count = 0
        cumulative_output_tokens = 0

        torch.cuda.reset_peak_memory_stats(DEVICE)
        torch.cuda.synchronize()
        t_wall_start = time.perf_counter()
        pending = self._build_pending_requests(prompts, enqueue_time=t_wall_start)

        if self.enable_stream:
            print("\n[动态流式输出]")

        while pending or active:
            active, completed_count = self._collect_active(
                active,
                completed,
                completed_count=completed_count,
                cumulative_output_tokens=cumulative_output_tokens,
                total_prompts=total_prompts,
                run_start_time=t_wall_start,
            )
            cumulative_output_tokens = sum(req.output_tokens for req in completed)
            if not pending and not active:
                break

            if self.enable_cornerparallel_pipeline:
                self._run_cornerparallel_iteration(pending, active)
                active, completed_count = self._collect_active(
                    active,
                    completed,
                    completed_count=completed_count,
                    cumulative_output_tokens=cumulative_output_tokens,
                    total_prompts=total_prompts,
                    run_start_time=t_wall_start,
                )
                cumulative_output_tokens = sum(req.output_tokens for req in completed)
            else:
                admitted = self._admit_pending(
                    pending,
                    remaining_slots=max(self.max_batch_size - len(active), 0),
                )
                if admitted:
                    active.extend(admitted)
                    if self.enable_mixed_prefill_decode:
                        decode_candidates = [
                            req for req in active
                            if req not in admitted and not req.finished and req.next_input_token is not None
                        ]
                        if decode_candidates:
                            self._mixed_step(
                                decode_requests=decode_candidates,
                                prefill_requests=admitted,
                            )
                        else:
                            self._prefill_requests(admitted)
                    else:
                        self._prefill_requests(admitted)
                    active, completed_count = self._collect_active(
                        active,
                        completed,
                        completed_count=completed_count,
                        cumulative_output_tokens=cumulative_output_tokens,
                        total_prompts=total_prompts,
                        run_start_time=t_wall_start,
                    )
                    cumulative_output_tokens = sum(req.output_tokens for req in completed)

                if active:
                    self._decode_step(active)
                    active, completed_count = self._collect_active(
                        active,
                        completed,
                        completed_count=completed_count,
                        cumulative_output_tokens=cumulative_output_tokens,
                        total_prompts=total_prompts,
                        run_start_time=t_wall_start,
                    )
                    cumulative_output_tokens = sum(req.output_tokens for req in completed)

        torch.cuda.synchronize()
        wall_time_sec = time.perf_counter() - t_wall_start
        if self.enable_stream:
            print()

        completed.sort(key=lambda req: req.request_id)
        results = [self._request_to_result(req) for req in completed]
        summary = self._build_summary(results, wall_time_sec)
        return results, summary

    def _collect_active(
        self,
        active: Sequence[DynamicRequest],
        completed: list[DynamicRequest],
        *,
        completed_count: int,
        cumulative_output_tokens: int,
        total_prompts: int,
        run_start_time: float,
    ) -> tuple[list[DynamicRequest], int]:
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

    def _run_cornerparallel_iteration(
        self,
        pending: Deque[DynamicRequest],
        active: list[DynamicRequest],
    ) -> None:
        admitted = self._admit_pending(
            pending,
            remaining_slots=max(self.max_batch_size - len(active), 0),
        )
        if admitted:
            active.extend(admitted)

        prefill_candidates = [
            req for req in active if req.in_prefill_phase and not req.finished
        ]
        prefill_candidates.sort(key=lambda r: r.cornerparallel_index)
        prefill_requests = prefill_candidates[:self.cornerparallel_prefill_per_step]

        decode_candidates = [
            req for req in active
            if (not req.in_prefill_phase) and (not req.finished) and (req.next_input_token is not None)
        ]
        decode_requests = self._select_cornerparallel_decode_requests(
            decode_candidates,
            prefill_requests=prefill_requests,
            max_decode_slots=max(self.max_batch_size - len(prefill_requests), 0),
        )

        if self.enable_mixed_prefill_decode and prefill_requests and decode_requests:
            self._mixed_step(
                decode_requests=decode_requests,
                prefill_requests=prefill_requests,
            )
            return

        if prefill_requests and decode_requests:
            self._prefill_requests(prefill_requests)
            self._decode_step(decode_requests)
            return

        if prefill_requests:
            self._prefill_requests(prefill_requests)
            return

        if decode_requests:
            self._decode_step(decode_requests)
            return

        # 防止在极端配置下空转：回退到常规 decode 推进。
        fallback_decode = [req for req in active if not req.finished and req.next_input_token is not None]
        if fallback_decode:
            self._decode_step(fallback_decode)

    def _select_cornerparallel_decode_requests(
        self,
        decode_candidates: Sequence[DynamicRequest],
        prefill_requests: Sequence[DynamicRequest],
        max_decode_slots: int,
    ) -> list[DynamicRequest]:
        if max_decode_slots <= 0 or not decode_candidates:
            return []

        # 严格对角流水：以当前 prefill 请求为锚点，只选择 t-s 且 stage=s 的 decode。
        if prefill_requests:
            anchor = prefill_requests[0].cornerparallel_index
            req_by_idx = {req.cornerparallel_index: req for req in decode_candidates}
            selected = []
            max_stage = self.cornerparallel_window_k if self.cornerparallel_window_k > 1 else (max_decode_slots + 1)
            for stage in range(1, max_stage):
                if len(selected) >= max_decode_slots:
                    break
                target_idx = anchor - stage
                req = req_by_idx.get(target_idx)
                if req is None:
                    continue
                if req.output_tokens != stage:
                    continue
                selected.append(req)
            return selected

        # 尾段无 prefill 时回退：按准入顺序推进 decode，防止排空阶段卡住。
        ordered = sorted(decode_candidates, key=lambda r: r.cornerparallel_index)
        return ordered[:max_decode_slots]

    def _mixed_step(
        self,
        decode_requests: Sequence[DynamicRequest],
        prefill_requests: Sequence[DynamicRequest],
    ):
        for req in prefill_requests:
            self._ensure_tokenized(req)
        for req in decode_requests:
            req.seq_state.ensure_blocks_for(req.seq_state.seq_len + 1)

        prefill_inputs, prefill_chunk_lens = self._build_prefill_chunk_batch(prefill_requests)
        q_len = prefill_inputs["input_ids"].shape[1]
        prefill_bsz = len(prefill_requests)
        decode_bsz = len(decode_requests)
        bsz = prefill_bsz + decode_bsz
        last_col = q_len - 1

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id 不能为空")

        input_ids = torch.full(
            (bsz, q_len),
            fill_value=pad_token_id,
            dtype=torch.long,
            device=DEVICE,
        )
        attention_mask = torch.zeros(
            (bsz, q_len),
            dtype=torch.long,
            device=DEVICE,
        )
        position_ids = torch.zeros(
            (bsz, q_len),
            dtype=torch.long,
            device=DEVICE,
        )

        input_ids[:prefill_bsz] = prefill_inputs["input_ids"]
        attention_mask[:prefill_bsz] = prefill_inputs["attention_mask"]
        position_ids[:prefill_bsz] = prefill_inputs["position_ids"]

        for i, req in enumerate(decode_requests):
            row = prefill_bsz + i
            input_ids[row, last_col] = int(req.next_input_token)
            attention_mask[row, last_col] = 1
            position_ids[row, last_col] = req.seq_state.seq_len

        self.ctx.seq_states = [req.seq_state for req in prefill_requests] + [
            req.seq_state for req in decode_requests
        ]
        self.ctx.prompt_lens = prefill_chunk_lens + [1] * decode_bsz
        self.ctx.is_prefill = True
        self.ctx.decode_block_table = None
        self.ctx.decode_seq_lens = None
        self.ctx.seq_modes = ["prefill"] * prefill_bsz + ["decode"] * decode_bsz
        self.ctx.seq_decode_query_pos = [-1] * prefill_bsz + [last_col] * decode_bsz

        for req, chunk_len in zip(prefill_requests, prefill_chunk_lens):
            req.seq_state.ensure_blocks_for(req.seq_state.seq_len + chunk_len)

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )

        self.ctx.seq_modes = []
        self.ctx.seq_decode_query_pos = []
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)
        now = time.perf_counter()

        for i, req in enumerate(prefill_requests):
            token_id = int(next_tokens[i].item())
            chunk_len = prefill_chunk_lens[i]
            req.seq_state.seq_len += chunk_len
            req.prefill_cursor += chunk_len
            if req.in_prefill_phase:
                req.next_input_token = self._prompt_token_at(req, req.prefill_cursor)
            else:
                req.generated_ids.append(token_id)
                req.first_token_time = now
                self._stream_token(req.request_id, token_id)
                if self._should_finish(req, token_id):
                    req.mark_finished(now)
                    req.release()
                    req.next_input_token = None
                else:
                    req.next_input_token = token_id

        for i, req in enumerate(decode_requests):
            token_id = int(next_tokens[prefill_bsz + i].item())
            was_prefill_phase = req.in_prefill_phase
            self._handle_decode_output(req, token_id, now, was_prefill_phase)

    def _build_pending_requests(
        self,
        prompts: Sequence[str],
        enqueue_time: float,
    ) -> Deque[DynamicRequest]:
        pending = deque()
        for request_id, prompt in enumerate(prompts):
            pending.append(
                DynamicRequest(
                    request_id=request_id,
                    prompt=prompt,
                    max_new_tokens=self.max_new_tokens,
                    enqueue_time=enqueue_time,
                    seq_state=SequenceState(
                        self.ctx.allocator,
                        self.ctx.kv_pool.block_size,
                    ),
                )
            )
        return pending

    def _admit_pending(
        self,
        pending: Deque[DynamicRequest],
        remaining_slots: int,
    ) -> list[DynamicRequest]:
        if remaining_slots <= 0 or not pending:
            return []

        admitted = []
        total_prefill_tokens = 0
        deferred: Deque[DynamicRequest] = deque()
        scan_limit = len(pending)
        scanned = 0

        while pending and len(admitted) < remaining_slots and scanned < scan_limit:
            candidate = pending.popleft()
            scanned += 1
            self._ensure_tokenized(candidate)
            candidate_chunk_tokens = self._next_prefill_chunk_len(candidate)

            fits_budget = total_prefill_tokens + candidate_chunk_tokens <= self.max_batch_prefill_tokens
            if not admitted and candidate_chunk_tokens > self.max_batch_prefill_tokens:
                fits_budget = True

            if fits_budget:
                admitted.append(candidate)
                total_prefill_tokens += candidate_chunk_tokens
            else:
                deferred.append(candidate)

        while deferred:
            pending.appendleft(deferred.pop())

        if not admitted and pending and remaining_slots > 0:
            candidate = pending.popleft()
            self._ensure_tokenized(candidate)
            admitted.append(candidate)

        admit_time = time.perf_counter()
        for req in admitted:
            req.admit_time = admit_time
            if req.cornerparallel_index < 0:
                req.cornerparallel_index = self._cornerparallel_admit_counter
                self._cornerparallel_admit_counter += 1
        return admitted

    def _ensure_tokenized(self, req: DynamicRequest):
        if req.token_cache_entry is not None:
            return
        token_cache_entry = self.token_cache.encode_prompt(req.prompt)
        req.token_cache_entry = token_cache_entry
        req.formatted_prompt = token_cache_entry.formatted_prompt
        req.prompt_tokens = token_cache_entry.prompt_tokens

    def _next_prefill_chunk_len(self, req: DynamicRequest) -> int:
        remain = max(req.prompt_tokens - req.prefill_cursor, 0)
        if self.prefill_chunk_size <= 0:
            return remain
        return min(remain, self.prefill_chunk_size)

    def _prompt_token_at(self, req: DynamicRequest, index: int) -> int:
        if req.token_cache_entry is None:
            raise RuntimeError("token_cache_entry 不存在，无法读取 prompt token")
        return int(req.token_cache_entry.input_ids[index].item())

    def _build_prefill_chunk_batch(
        self,
        requests: Sequence[DynamicRequest],
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        if not requests:
            raise ValueError("requests 不能为空")

        chunk_lens = [self._next_prefill_chunk_len(req) for req in requests]
        if any(length <= 0 for length in chunk_lens):
            raise ValueError("chunk 长度必须大于 0")

        max_len = max(chunk_lens)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("tokenizer.pad_token_id 不能为空")

        input_ids = torch.full(
            (len(requests), max_len),
            fill_value=pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(requests), max_len), dtype=torch.long)
        position_ids = torch.zeros((len(requests), max_len), dtype=torch.long)

        for row, req in enumerate(requests):
            entry = req.token_cache_entry
            if entry is None:
                raise RuntimeError("token_cache_entry 不存在，无法构建 chunk prefill batch")
            chunk_len = chunk_lens[row]
            start = req.prefill_cursor
            end = start + chunk_len
            input_ids[row, -chunk_len:] = entry.input_ids[start:end]
            attention_mask[row, -chunk_len:] = entry.attention_mask[start:end]
            position_ids[row, -chunk_len:] = torch.arange(
                start, end, dtype=torch.long
            )

        return {
            "input_ids": input_ids.to(DEVICE),
            "attention_mask": attention_mask.to(DEVICE),
            "position_ids": position_ids.to(DEVICE),
        }, chunk_lens

    def _handle_decode_output(
        self,
        req: DynamicRequest,
        token_id: int,
        now: float,
        was_prefill_phase: bool,
    ):
        req.seq_state.seq_len += 1
        if was_prefill_phase:
            req.prefill_cursor += 1
            if req.in_prefill_phase:
                req.next_input_token = self._prompt_token_at(req, req.prefill_cursor)
                return

            req.generated_ids.append(token_id)
            if req.first_token_time is None:
                req.first_token_time = now
            self._stream_token(req.request_id, token_id)
            if self._should_finish(req, token_id):
                req.mark_finished(now)
                req.release()
                req.next_input_token = None
            else:
                req.next_input_token = token_id
            return

        req.generated_ids.append(token_id)
        self._stream_token(req.request_id, token_id)
        if self._should_finish(req, token_id):
            req.mark_finished(now)
            req.release()
            req.next_input_token = None
        else:
            req.next_input_token = token_id

    def _prefill_requests(self, requests: Sequence[DynamicRequest]):
        for req in requests:
            self._ensure_tokenized(req)
        inputs, chunk_lens = self._build_prefill_chunk_batch(requests)

        self.ctx.seq_states = [req.seq_state for req in requests]
        self.ctx.prompt_lens = chunk_lens
        self.ctx.is_prefill = True
        self.ctx.decode_block_table = None
        self.ctx.decode_seq_lens = None
        self.ctx.seq_modes = []
        self.ctx.seq_decode_query_pos = []

        for req, chunk_len in zip(requests, chunk_lens):
            req.seq_state.ensure_blocks_for(req.seq_state.seq_len + chunk_len)

        with torch.inference_mode():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                position_ids=inputs["position_ids"],
                use_cache=False,
            )
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)

        now = time.perf_counter()
        for req, chunk_len, token in zip(requests, chunk_lens, next_tokens):
            token_id = int(token.item())
            req.seq_state.seq_len += chunk_len
            req.prefill_cursor += chunk_len
            if req.in_prefill_phase:
                req.next_input_token = self._prompt_token_at(req, req.prefill_cursor)
            else:
                req.generated_ids.append(token_id)
                req.first_token_time = now
                self._stream_token(req.request_id, token_id)
                if self._should_finish(req, token_id):
                    req.mark_finished(now)
                    req.release()
                    req.next_input_token = None
                else:
                    req.next_input_token = token_id

    def _decode_step(self, requests: Sequence[DynamicRequest]):
        for req in requests:
            req.seq_state.ensure_blocks_for(req.seq_state.seq_len + 1)

        self.ctx.seq_states = [req.seq_state for req in requests]
        self.ctx.prompt_lens = [req.prompt_tokens for req in requests]
        self.ctx.is_prefill = False
        self.ctx.seq_modes = []
        self.ctx.seq_decode_query_pos = []

        input_ids = torch.tensor(
            [[req.next_input_token] for req in requests],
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

        with torch.inference_mode():
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
            )
        self.ctx.decode_block_table = None
        self.ctx.decode_seq_lens = None
        self.ctx.decode_phys_blocks = None
        self.ctx.decode_slot_offsets = None
        next_tokens = outputs.logits[:, -1, :].argmax(dim=-1)

        now = time.perf_counter()
        for req, token in zip(requests, next_tokens):
            token_id = int(token.item())
            was_prefill_phase = req.in_prefill_phase
            self._handle_decode_output(req, token_id, now, was_prefill_phase)

    def _stream_token(self, request_id: int, token_id: int):
        if not self.enable_stream:
            return
        text = self.tokenizer.decode([token_id], skip_special_tokens=True)
        print(f"  [req{request_id}] {text}", end="", flush=True)

    def _should_finish(self, req: DynamicRequest, token_id: int) -> bool:
        return req.output_tokens >= req.max_new_tokens or token_id in self.eos_token_ids

    def _request_to_result(self, req: DynamicRequest) -> dict:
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
        prefill_tps = req.prompt_tokens / (prefill_latency_ms / 1000) if prefill_latency_ms > 0 else 0.0
        decode_tps = (
            decode_tokens / (decode_latency_ms / 1000)
            if decode_latency_ms > 0 and decode_tokens > 0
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
            "dynamic_mode": "paged_attention",
            "mixed_prefill_decode": self.enable_mixed_prefill_decode,
            "cornerparallel_pipeline": self.enable_cornerparallel_pipeline,
            "cornerparallel_window_k": self.cornerparallel_window_k,
            "cornerparallel_prefill_per_step": self.cornerparallel_prefill_per_step,
            "prefill_chunk_size": self.prefill_chunk_size,
            "num_blocks": self.num_blocks,
        }
        summary.update(self.token_cache.stats())
        return summary
