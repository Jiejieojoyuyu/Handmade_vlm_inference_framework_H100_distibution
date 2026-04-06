from __future__ import annotations

import json
import re
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

import torch

from .config import SchedulerConfig
from .distributed import ParallelContext
from .metrics import ServiceMetrics
from .runtime import QwenRuntime


CMD_STOP = 0
CMD_PREFILL = 1
CMD_DECODE = 2
CMD_COMPRESS = 3
CMD_RELEASE = 4
_HEADER_SIZE = 4
_LINE_START_TRUNCATION_MARKERS = (
    "\n用户：",
    "\n用户:",
    "\nassistant:",
    "\nAssistant:",
    "\nuser:",
    "\nUser:",
)
_LEADING_GARBAGE_LINES = {
    "",
    "<think>",
    "</think>",
    "用户：",
    "用户:",
    "assistant:",
    "Assistant:",
    "user:",
    "User:",
}
_USER_META_PREFIXES = (
    "用户问：",
    "用户问:",
    "用户要求",
    "问题：",
    "问题:",
    "user:",
    "User:",
)
_THINK_META_PREFIXES = (
    "Assistant 思考：",
    "Assistant 思考:",
    "assistant 思考：",
    "assistant 思考:",
    "助手思考：",
    "助手思考:",
    "思考：",
    "思考:",
    "<think>",
    "</think>",
)
_ANSWER_META_PREFIXES = (
    "助手回答：",
    "助手回答:",
    "回答：",
    "回答:",
    "最终回答：",
    "最终回答:",
    "assistant:",
    "Assistant:",
)
_INLINE_META_PATTERNS = (
    re.compile(r"^\s*用户问[:：]?(.*?)\s*[，,]\s*我回[:：]?(.*)\s*$"),
    re.compile(r"^\s*用户问[:：]?(.*?)\s*助手回答[:：]?(.*)\s*$"),
)


def normalize_stop_strings(stop_strings: Iterable[str] | None) -> tuple[str, ...]:
    if stop_strings is None:
        return ()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in stop_strings:
        value = raw.strip()
        if not value or value in seen:
            continue
        seen.add(value)
        normalized.append(value)
    return tuple(normalized)


def find_stop_string(text: str, stop_strings: Iterable[str]) -> tuple[int, str] | None:
    best_pos: int | None = None
    best_marker: str | None = None
    for marker in stop_strings:
        pos = text.find(marker)
        if pos < 0:
            continue
        if best_pos is None or pos < best_pos or (pos == best_pos and len(marker) > len(best_marker or "")):
            best_pos = pos
            best_marker = marker
    if best_pos is None or best_marker is None:
        return None
    return best_pos, best_marker


def consume_stream_text(buffer: str, stop_strings: tuple[str, ...]) -> tuple[str, str, str | None]:
    matched = find_stop_string(buffer, stop_strings)
    if matched is not None:
        pos, marker = matched
        return buffer[:pos], "", marker
    max_span = max((len(item) for item in stop_strings), default=0)
    hold = max(max_span - 1, 0)
    if hold == 0:
        return buffer, "", None
    if len(buffer) <= hold:
        return "", buffer, None
    return buffer[:-hold], buffer[-hold:], None


def sanitize_output_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n")
    for marker in _LINE_START_TRUNCATION_MARKERS:
        pos = cleaned.find(marker)
        if pos >= 0:
            cleaned = cleaned[:pos]
    stripped = cleaned.strip()
    for pattern in _INLINE_META_PATTERNS:
        matched = pattern.match(stripped)
        if matched is not None:
            candidate = matched.group(matched.lastindex or 1).strip()
            if candidate:
                stripped = candidate
                cleaned = candidate
                break
    lines = cleaned.split("\n")
    out_lines: list[str] = []
    saw_content = False
    for raw_line in lines:
        line = raw_line.strip()
        if line in _LEADING_GARBAGE_LINES or not line:
            continue
        if line.startswith(_THINK_META_PREFIXES):
            continue
        if line.startswith(_USER_META_PREFIXES):
            if saw_content:
                break
            continue
        if line.startswith(_ANSWER_META_PREFIXES):
            for prefix in _ANSWER_META_PREFIXES:
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
                    break
        if not line:
            continue
        out_lines.append(line)
        saw_content = True
    if out_lines:
        return "\n".join(out_lines).strip()
    return stripped


@dataclass(slots=True)
class GenerationHandle:
    request_id: str
    events: queue.Queue
    done: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None
    error: str | None = None

    def wait(self, timeout: float | None = None) -> dict:
        if not self.done.wait(timeout):
            raise TimeoutError("请求执行超时")
        if self.error is not None:
            raise RuntimeError(self.error)
        assert self.result is not None
        return self.result


@dataclass(slots=True)
class ScheduledRequest:
    request_id: str
    prompt: str
    system_prompt: str | None
    max_new_tokens: int
    stream: bool
    use_chat_template: bool
    stop_token_ids: set[int]
    stop_strings: tuple[str, ...]
    handle: GenerationHandle
    slot_id: int | None = None
    token_cache_entry: object | None = None
    prompt_tokens: int = 0
    prefill_cursor: int = 0
    next_input_token: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    output_text: str = ""
    pending_text: str = ""
    matched_stop_string: str | None = None
    enqueue_time: float = field(default_factory=time.perf_counter)
    admit_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    finish_reason: str | None = None
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    expert_dispatch_ms: float = 0.0
    ep_comm_ms: float = 0.0
    scheduler_cmd_ms: float = 0.0
    peak_cuda_mem_gb: float = 0.0
    decode_steps: int = 0

    @property
    def in_prefill_phase(self) -> bool:
        return self.prefill_cursor < self.prompt_tokens

    @property
    def output_tokens(self) -> int:
        return len(self.generated_ids)

    def mark_finished(self, finish_reason: str) -> None:
        self.finish_time = time.perf_counter()
        self.finish_reason = finish_reason


class DistributedExecutor:
    def __init__(self, runtime: QwenRuntime, parallel_ctx: ParallelContext):
        self.runtime = runtime
        self.parallel_ctx = parallel_ctx
        self.max_batch_size = runtime.app_config.scheduler.max_batch_size
        self.max_prefill_len = max(
            runtime.app_config.scheduler.max_batch_prefill_tokens,
            int(getattr(runtime.hf_config, "max_position_embeddings", 0) or 0),
            int(runtime.app_config.model.max_position_embeddings_override or 0),
        )
        device = self.parallel_ctx.device
        self._header = torch.empty(_HEADER_SIZE, dtype=torch.int32, device=device)
        self._prefill_meta = torch.empty(3 * self.max_batch_size, dtype=torch.int32, device=device)
        self._decode_meta = torch.empty(2 * self.max_batch_size, dtype=torch.int32, device=device)
        self._slot_buffer = torch.empty(self.max_batch_size, dtype=torch.int32, device=device)
        packed_prefill = self.max_batch_size * max(self.max_prefill_len, 1)
        self._prefill_input_ids = torch.empty(packed_prefill, dtype=torch.long, device=device)
        self._prefill_position_ids = torch.empty(packed_prefill, dtype=torch.long, device=device)
        self._decode_input_ids = torch.empty(self.max_batch_size, dtype=torch.long, device=device)

    def prefill(
        self,
        *,
        slot_ids: list[int],
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        valid_lens: list[int],
        final_chunk_flags: list[bool],
    ) -> torch.Tensor:
        if self.parallel_ctx.distributed:
            t0 = time.perf_counter()
            batch_size = len(slot_ids)
            max_len = input_ids.shape[1]
            self._header[:] = torch.tensor(
                [CMD_PREFILL, batch_size, max_len, 0],
                dtype=torch.int32,
                device=self.parallel_ctx.device,
            )
            meta_view = self._prefill_meta_view(batch_size)
            meta_view[0].copy_(torch.tensor(slot_ids, dtype=torch.int32, device=self.parallel_ctx.device))
            meta_view[1].copy_(torch.tensor(valid_lens, dtype=torch.int32, device=self.parallel_ctx.device))
            meta_view[2].copy_(
                torch.tensor(
                    final_chunk_flags,
                    dtype=torch.int32,
                    device=self.parallel_ctx.device,
                )
            )
            packed_tokens = batch_size * max_len
            self._prefill_input_ids[:packed_tokens].copy_(input_ids.reshape(-1))
            self._prefill_position_ids[:packed_tokens].copy_(position_ids.reshape(-1))
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)
            self.parallel_ctx.broadcast_tensor_(self._prefill_meta[: 3 * batch_size], src=0)
            self.parallel_ctx.broadcast_tensor_(self._prefill_input_ids[:packed_tokens], src=0)
            self.parallel_ctx.broadcast_tensor_(self._prefill_position_ids[:packed_tokens], src=0)
            self.runtime.profiler.add("scheduler_cmd_ms", (time.perf_counter() - t0) * 1000.0)
        return self.runtime.prefill(
            slot_ids=slot_ids,
            input_ids=input_ids,
            position_ids=position_ids,
            valid_lens=valid_lens,
            final_chunk_flags=final_chunk_flags,
        )

    def decode(
        self,
        *,
        slot_ids: list[int],
        input_ids: torch.Tensor,
        score_slot_ids: set[int],
    ) -> torch.Tensor:
        if self.parallel_ctx.distributed:
            t0 = time.perf_counter()
            batch_size = len(slot_ids)
            self._header[:] = torch.tensor(
                [CMD_DECODE, batch_size, 0, 0],
                dtype=torch.int32,
                device=self.parallel_ctx.device,
            )
            decode_view = self._decode_meta_view(batch_size)
            decode_view[0].copy_(torch.tensor(slot_ids, dtype=torch.int32, device=self.parallel_ctx.device))
            decode_view[1].copy_(
                torch.tensor(
                [1 if slot_id in score_slot_ids else 0 for slot_id in slot_ids],
                dtype=torch.int32,
                device=self.parallel_ctx.device,
                )
            )
            self._decode_input_ids[:batch_size].copy_(input_ids)
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)
            self.parallel_ctx.broadcast_tensor_(self._decode_meta[: 2 * batch_size], src=0)
            self.parallel_ctx.broadcast_tensor_(self._decode_input_ids[:batch_size], src=0)
            self.runtime.profiler.add("scheduler_cmd_ms", (time.perf_counter() - t0) * 1000.0)
        return self.runtime.decode(
            slot_ids=slot_ids,
            input_ids=input_ids,
            score_slot_ids=score_slot_ids,
        )

    def compress(self, slot_ids: list[int]) -> dict[int, int]:
        if self.parallel_ctx.distributed:
            t0 = time.perf_counter()
            batch_size = len(slot_ids)
            self._header[:] = torch.tensor([CMD_COMPRESS, batch_size, 0, 0], dtype=torch.int32, device=self.parallel_ctx.device)
            self._slot_buffer[:batch_size] = torch.tensor(slot_ids, dtype=torch.int32, device=self.parallel_ctx.device)
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)
            self.parallel_ctx.broadcast_tensor_(self._slot_buffer[:batch_size], src=0)
            self.runtime.profiler.add("scheduler_cmd_ms", (time.perf_counter() - t0) * 1000.0)
        return self.runtime.maybe_compress(slot_ids)

    def release_slots(self, slot_ids: Iterable[int]) -> None:
        slot_ids = list(slot_ids)
        if not slot_ids:
            return
        if self.parallel_ctx.distributed:
            t0 = time.perf_counter()
            batch_size = len(slot_ids)
            self._header[:] = torch.tensor([CMD_RELEASE, batch_size, 0, 0], dtype=torch.int32, device=self.parallel_ctx.device)
            self._slot_buffer[:batch_size] = torch.tensor(slot_ids, dtype=torch.int32, device=self.parallel_ctx.device)
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)
            self.parallel_ctx.broadcast_tensor_(self._slot_buffer[:batch_size], src=0)
            self.runtime.profiler.add("scheduler_cmd_ms", (time.perf_counter() - t0) * 1000.0)
        for slot_id in slot_ids:
            self.runtime.release_slot(slot_id)

    def stop_workers(self) -> None:
        if self.parallel_ctx.distributed:
            self._header[:] = torch.tensor([CMD_STOP, 0, 0, 0], dtype=torch.int32, device=self.parallel_ctx.device)
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)

    def worker_loop(self) -> None:
        if self.parallel_ctx.is_rank0:
            return
        device = self.parallel_ctx.device
        while True:
            self.parallel_ctx.broadcast_tensor_(self._header, src=0)
            cmd, batch_size, max_len, _ = [int(x) for x in self._header.tolist()]
            if cmd == CMD_STOP:
                return
            if cmd == CMD_PREFILL:
                packed_tokens = batch_size * max_len
                self.parallel_ctx.broadcast_tensor_(self._prefill_meta[: 3 * batch_size], src=0)
                self.parallel_ctx.broadcast_tensor_(self._prefill_input_ids[:packed_tokens], src=0)
                self.parallel_ctx.broadcast_tensor_(self._prefill_position_ids[:packed_tokens], src=0)
                meta_view = self._prefill_meta_view(batch_size)
                input_ids = self._prefill_input_ids[:packed_tokens].view(batch_size, max_len)
                position_ids = self._prefill_position_ids[:packed_tokens].view(batch_size, max_len)
                self.runtime.prefill(
                    slot_ids=meta_view[0].tolist(),
                    input_ids=input_ids,
                    position_ids=position_ids,
                    valid_lens=meta_view[1].tolist(),
                    final_chunk_flags=[bool(x) for x in meta_view[2].tolist()],
                )
                continue
            if cmd == CMD_DECODE:
                self.parallel_ctx.broadcast_tensor_(self._decode_meta[: 2 * batch_size], src=0)
                self.parallel_ctx.broadcast_tensor_(self._decode_input_ids[:batch_size], src=0)
                decode_view = self._decode_meta_view(batch_size)
                score_slot_ids = {
                    int(decode_view[0, idx].item())
                    for idx in range(batch_size)
                    if int(decode_view[1, idx].item()) == 1
                }
                self.runtime.decode(
                    slot_ids=decode_view[0].tolist(),
                    input_ids=self._decode_input_ids[:batch_size],
                    score_slot_ids=score_slot_ids,
                )
                continue
            if cmd == CMD_COMPRESS:
                self.parallel_ctx.broadcast_tensor_(self._slot_buffer[:batch_size], src=0)
                self.runtime.maybe_compress(self._slot_buffer[:batch_size].tolist())
                continue
            if cmd == CMD_RELEASE:
                self.parallel_ctx.broadcast_tensor_(self._slot_buffer[:batch_size], src=0)
                for slot_id in self._slot_buffer[:batch_size].tolist():
                    self.runtime.release_slot(slot_id)
                continue
            raise RuntimeError(f"未知 worker command: {cmd}")

    def _prefill_meta_view(self, batch_size: int) -> torch.Tensor:
        return self._prefill_meta[: 3 * batch_size].view(3, batch_size)

    def _decode_meta_view(self, batch_size: int) -> torch.Tensor:
        return self._decode_meta[: 2 * batch_size].view(2, batch_size)


class InferenceScheduler:
    def __init__(
        self,
        *,
        runtime: QwenRuntime,
        executor: DistributedExecutor,
        config: SchedulerConfig,
        metrics: ServiceMetrics | None = None,
    ):
        self.runtime = runtime
        self.executor = executor
        self.config = config
        self.metrics = metrics or ServiceMetrics()
        self._pending: deque[ScheduledRequest] = deque()
        self._active: list[ScheduledRequest] = []
        self._lock = threading.Lock()
        self._request_counter = 0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def submit(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        max_new_tokens: int,
        stream: bool,
        use_chat_template: bool,
        stop_token_ids: set[int] | None = None,
        stop_strings: Iterable[str] | None = None,
    ) -> GenerationHandle:
        with self._lock:
            if len(self._pending) >= self.config.queue_max_size:
                raise RuntimeError("服务队列已满")
            request_id = f"req-{self._request_counter}"
            self._request_counter += 1
            handle = GenerationHandle(request_id=request_id, events=queue.Queue())
            req = ScheduledRequest(
                request_id=request_id,
                prompt=prompt,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                stream=stream,
                use_chat_template=use_chat_template,
                stop_token_ids=stop_token_ids or set(),
                stop_strings=normalize_stop_strings(stop_strings),
                handle=handle,
            )
            self._pending.append(req)
            self.metrics.set_queue(len(self._pending))
            self.metrics.inc_request("submitted")
        return handle

    def shutdown(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def health(self) -> dict[str, object]:
        with self._lock:
            return {
                "pending": len(self._pending),
                "active": len(self._active),
                "num_free_blocks": self.runtime.kv_cache.allocator.num_free,
                "num_blocks": self.runtime.kv_cache.num_blocks,
            }

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                did_work = False
                with self._lock:
                    self._active = [req for req in self._active if req.finish_time is None]
                    self.metrics.set_active(len(self._active))
                    self.metrics.set_queue(len(self._pending))
                    self._admit_pending()
                    prefill_batch = self._select_prefill_batch()
                    decode_batch = [
                        req for req in self._active
                        if (not req.in_prefill_phase) and req.finish_time is None and req.next_input_token is not None
                    ]

                if prefill_batch:
                    self._prefill_requests(prefill_batch)
                    did_work = True
                if decode_batch and (self.config.mixed_prefill_decode or not prefill_batch):
                    self._decode_requests(decode_batch)
                    did_work = True

                if not did_work:
                    time.sleep(self.config.scheduler_sleep_ms / 1000.0)
            except Exception as exc:
                self._fail_all(str(exc))
                time.sleep(self.config.scheduler_sleep_ms / 1000.0)

    def _admit_pending(self) -> None:
        remaining_slots = self.config.max_batch_size - len(self._active)
        while self._pending and remaining_slots > 0:
            candidate = self._pending[0]
            entry = self.runtime.token_cache.encode(
                candidate.prompt,
                system_prompt=candidate.system_prompt,
                use_chat_template=candidate.use_chat_template,
            )
            total_blocks = math_ceil_div(entry.prompt_tokens + candidate.max_new_tokens, self.runtime.kv_cache.block_size)
            if total_blocks > self.runtime.kv_cache.allocator.num_free:
                break
            candidate.token_cache_entry = entry
            candidate.prompt_tokens = entry.prompt_tokens
            candidate.slot_id = self.runtime.acquire_slot()
            candidate.admit_time = time.perf_counter()
            self._active.append(candidate)
            self._pending.popleft()
            remaining_slots -= 1

    def _select_prefill_batch(self) -> list[ScheduledRequest]:
        prefill_candidates = [
            req for req in self._active if req.in_prefill_phase and req.finish_time is None
        ]
        if not prefill_candidates:
            return []
        selected: list[ScheduledRequest] = []
        total_tokens = 0
        for req in prefill_candidates:
            chunk_len = self._next_prefill_chunk_len(req)
            if not selected or total_tokens + chunk_len <= self.config.max_batch_prefill_tokens:
                selected.append(req)
                total_tokens += chunk_len
        return selected

    def _next_prefill_chunk_len(self, req: ScheduledRequest) -> int:
        remain = max(req.prompt_tokens - req.prefill_cursor, 0)
        chunk_size = self.config.prefill_chunk_size
        if chunk_size <= 0 or len(self._active) <= 1:
            return remain
        return min(remain, chunk_size)

    def _prefill_requests(self, requests: list[ScheduledRequest]) -> None:
        device = self.runtime.parallel_ctx.device
        chunk_lens = [self._next_prefill_chunk_len(req) for req in requests]
        max_len = max(chunk_lens)
        input_ids = torch.zeros((len(requests), max_len), dtype=torch.long, device=device)
        position_ids = torch.zeros((len(requests), max_len), dtype=torch.long, device=device)
        slot_ids = []
        final_chunk_flags = []
        for row, req in enumerate(requests):
            entry = req.token_cache_entry
            assert entry is not None and req.slot_id is not None
            start = req.prefill_cursor
            end = start + chunk_lens[row]
            input_ids[row, : chunk_lens[row]] = entry.input_ids[start:end].to(device)
            position_ids[row, : chunk_lens[row]] = torch.arange(start, end, device=device)
            slot_ids.append(req.slot_id)
            final_chunk_flags.append(end >= req.prompt_tokens)

        before_profile = self.runtime.profiler.snapshot()
        next_tokens = self.executor.prefill(
            slot_ids=slot_ids,
            input_ids=input_ids,
            position_ids=position_ids,
            valid_lens=chunk_lens,
            final_chunk_flags=final_chunk_flags,
        )
        after_profile = self.runtime.profiler.snapshot()
        self._apply_profile_delta(requests, before_profile, after_profile)
        finished_prefill_slots = []
        for row, req in enumerate(requests):
            req.prefill_cursor += chunk_lens[row]
            if req.prefill_cursor < req.prompt_tokens:
                continue
            token_id = int(next_tokens[row].item())
            req.generated_ids.append(token_id)
            if req.first_token_time is None:
                req.first_token_time = time.perf_counter()
            stop_reason = self._consume_token_text(req, token_id)
            if self._should_finish(req, token_id) or stop_reason is not None:
                self._finalize_request(req, finish_reason=self._resolve_finish_reason(req, token_id, stop_reason))
            else:
                req.next_input_token = token_id
                finished_prefill_slots.append(req.slot_id)

        if finished_prefill_slots and self.runtime.kv_compressor is not None:
            before_events = self.runtime.kv_compressor.events
            before_saved = self.runtime.kv_compressor.tokens_saved
            self.executor.compress([slot_id for slot_id in finished_prefill_slots if slot_id is not None])
            self.metrics.inc_kv_events(self.runtime.kv_compressor.events - before_events)
            self.metrics.inc_kv_saved(self.runtime.kv_compressor.tokens_saved - before_saved)

    def _decode_requests(self, requests: list[ScheduledRequest]) -> None:
        device = self.runtime.parallel_ctx.device
        slot_ids = []
        input_ids = []
        score_slot_ids: set[int] = set()
        for req in requests:
            assert req.slot_id is not None and req.next_input_token is not None
            slot_ids.append(req.slot_id)
            input_ids.append(req.next_input_token)
            if self.runtime.kv_compressor is not None:
                slot = self.runtime.kv_cache.slots[req.slot_id]
                next_output_tokens = req.output_tokens + 1
                if self.runtime.kv_compressor.should_check_decode(next_output_tokens, slot.seq_len + 1):
                    score_slot_ids.add(req.slot_id)
        before_profile = self.runtime.profiler.snapshot()
        next_tokens = self.executor.decode(
            slot_ids=slot_ids,
            input_ids=torch.tensor(input_ids, dtype=torch.long, device=device),
            score_slot_ids=score_slot_ids,
        )
        after_profile = self.runtime.profiler.snapshot()
        self._apply_profile_delta(requests, before_profile, after_profile)

        compress_after: list[int] = []
        for row, req in enumerate(requests):
            token_id = int(next_tokens[row].item())
            req.generated_ids.append(token_id)
            req.decode_steps += 1
            stop_reason = self._consume_token_text(req, token_id)
            if self._should_finish(req, token_id) or stop_reason is not None:
                self._finalize_request(req, finish_reason=self._resolve_finish_reason(req, token_id, stop_reason))
            else:
                req.next_input_token = token_id
                if req.slot_id in score_slot_ids:
                    compress_after.append(req.slot_id)

        if compress_after and self.runtime.kv_compressor is not None:
            before_events = self.runtime.kv_compressor.events
            before_saved = self.runtime.kv_compressor.tokens_saved
            self.executor.compress(compress_after)
            self.metrics.inc_kv_events(self.runtime.kv_compressor.events - before_events)
            self.metrics.inc_kv_saved(self.runtime.kv_compressor.tokens_saved - before_saved)

    def _effective_stop_ids(self, req: ScheduledRequest) -> set[int]:
        return self.runtime.eos_token_ids | req.stop_token_ids

    def _should_finish(self, req: ScheduledRequest, token_id: int) -> bool:
        return req.output_tokens >= req.max_new_tokens or token_id in self._effective_stop_ids(req)

    def _consume_token_text(self, req: ScheduledRequest, token_id: int) -> str | None:
        piece = self.runtime.tokenizer.decode([token_id], skip_special_tokens=True)
        if not piece:
            return None
        req.pending_text += piece
        emit_text, remaining, matched = consume_stream_text(req.pending_text, req.stop_strings)
        req.pending_text = remaining
        if emit_text:
            req.output_text += emit_text
            req.handle.events.put({
                "event": "token",
                "token_id": token_id,
                "text": emit_text,
                "generated_tokens": req.output_tokens,
            })
        if matched is not None:
            req.matched_stop_string = matched
            return "stop_string"
        return None

    def _resolve_finish_reason(self, req: ScheduledRequest, token_id: int, stop_reason: str | None) -> str:
        if stop_reason == "stop_string":
            return "stop_string"
        if token_id in self._effective_stop_ids(req):
            return "eos"
        return "length"

    def _final_output_text(self, req: ScheduledRequest) -> str:
        final_text = req.output_text + req.pending_text
        return sanitize_output_text(final_text)

    def _finalize_request(self, req: ScheduledRequest, *, finish_reason: str) -> None:
        req.mark_finished(finish_reason)
        payload = self._build_result(req)
        req.handle.result = payload
        req.handle.events.put({"event": "done", "data": payload})
        req.handle.done.set()
        if req.slot_id is not None:
            self.executor.release_slots([req.slot_id])
        self.metrics.inc_request("completed")
        self.metrics.observe_latency(payload["metrics"]["service_latency_ms"])
        self.metrics.observe_ttft(payload["metrics"]["ttft_ms"])

    def _build_result(self, req: ScheduledRequest) -> dict:
        assert req.finish_time is not None
        ttft_ms = ((req.first_token_time or req.finish_time) - req.enqueue_time) * 1000
        queue_wait_ms = ((req.admit_time or req.enqueue_time) - req.enqueue_time) * 1000
        service_latency_ms = (req.finish_time - (req.admit_time or req.enqueue_time)) * 1000
        decode_ms_per_token = req.decode_ms / max(req.decode_steps, 1) if req.decode_steps > 0 else 0.0
        return {
            "request_id": req.request_id,
            "output_text": self._final_output_text(req),
            "finish_reason": req.finish_reason,
            "usage": {
                "prompt_tokens": req.prompt_tokens,
                "completion_tokens": req.output_tokens,
                "total_tokens": req.prompt_tokens + req.output_tokens,
            },
            "metrics": {
                "queue_wait_ms": round(queue_wait_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "service_latency_ms": round(service_latency_ms, 2),
                "decode_tps": round(max(req.output_tokens - 1, 0) / max((service_latency_ms - ttft_ms) / 1000, 1e-6), 2)
                if req.output_tokens > 1
                else 0.0,
                "prefill_ms": round(req.prefill_ms, 2),
                "decode_ms": round(req.decode_ms, 2),
                "decode_ms_per_token": round(decode_ms_per_token, 2),
                "expert_dispatch_ms": round(req.expert_dispatch_ms, 2),
                "ep_comm_ms": round(req.ep_comm_ms, 2),
                "scheduler_cmd_ms": round(req.scheduler_cmd_ms, 2),
                "peak_cuda_mem_gb": round(req.peak_cuda_mem_gb, 2),
                "peak_blocks": len(self.runtime.kv_cache.slots[req.slot_id].block_table) if req.slot_id is not None else 0,
                "kv_compress_events": self.runtime.kv_compressor.events if self.runtime.kv_compressor is not None else 0,
            },
        }

    def _apply_profile_delta(
        self,
        requests: list[ScheduledRequest],
        before: dict[str, float],
        after: dict[str, float],
    ) -> None:
        if not requests:
            return
        delta = self.runtime.profiler.delta(before, after)
        share = 1.0 / len(requests)
        for req in requests:
            req.prefill_ms += max(delta.get("prefill_ms", 0.0), 0.0) * share
            req.decode_ms += max(delta.get("decode_ms", 0.0), 0.0) * share
            req.expert_dispatch_ms += max(delta.get("expert_dispatch_ms", 0.0), 0.0) * share
            req.ep_comm_ms += max(delta.get("ep_comm_ms", 0.0), 0.0) * share
            req.scheduler_cmd_ms += max(delta.get("scheduler_cmd_ms", 0.0), 0.0) * share
            req.peak_cuda_mem_gb = max(req.peak_cuda_mem_gb, after.get("peak_cuda_mem_gb", 0.0))

    def _fail_all(self, error: str) -> None:
        with self._lock:
            active = list(self._active)
            pending = list(self._pending)
            self._active.clear()
            self._pending.clear()
        for req in active + pending:
            if req.slot_id is not None:
                self.executor.release_slots([req.slot_id])
            req.handle.error = error
            req.handle.events.put({"event": "error", "message": error})
            req.handle.done.set()
        self.metrics.inc_request("failed")


def sse_event_lines(event: dict) -> str:
    event_name = event["event"]
    payload = dict(event)
    payload.pop("event", None)
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def math_ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b
