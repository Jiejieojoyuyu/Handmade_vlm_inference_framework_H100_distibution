#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理主循环：
  infer_batch()   —— 批量推理（prefill + decode greedy）
  infer_single()  —— 单条推理（infer_batch 的包装）
"""

import time

import torch

from attention import PagedAttentionContext
from config import DEVICE, MAX_NEW_TOKENS
from token_cache import HFTokenCache
from cuda_graph import DecodeGraphRunner, ensure_fixed_bt_capacity


def _phase_metrics(
    input_tokens: int,
    output_tokens: int,
    prefill_ms: float,
    total_ms: float,
) -> dict:
    decode_tokens = max(output_tokens - 1, 0)
    decode_ms = max(total_ms - prefill_ms, 0.0)

    prefill_tps = input_tokens / (prefill_ms / 1000) if prefill_ms > 0 else 0.0
    decode_tps = decode_tokens / (decode_ms / 1000) if decode_ms > 0 and decode_tokens > 0 else 0.0
    return {
        "prefill_latency_ms": round(prefill_ms, 2),
        "decode_latency_ms": round(decode_ms, 2),
        "prefill_tokens": input_tokens,
        "decode_tokens": decode_tokens,
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
    }


def _init_preallocated_metadata(
    ctx: PagedAttentionContext,
    bsz: int,
    device: str,
) -> torch.Tensor:
    """
    在 decode 循环开始前一次性分配 block_table / seq_lens / pos_ids 张量，
    并将初始值从 Python list 写入。后续每步只做原地 +1，避免反复 torch.tensor()。

    返回 pos_ids tensor（[bsz, 1] int64），同时将 block_table 和 seq_lens 写入 ctx。
    """
    # 预留 8 个额外 block slot，避免前几步触发扩容
    max_blocks = max(len(s.block_table) for s in ctx.seq_states)
    cap = max(max_blocks + 8, 16)

    bt = torch.zeros(bsz, cap, dtype=torch.int32, device=device)
    sl = torch.zeros(bsz, dtype=torch.int32, device=device)
    pos = torch.zeros(bsz, 1, dtype=torch.long, device=device)
    phys = torch.zeros(bsz, dtype=torch.int32, device=device)
    slot = torch.zeros(bsz, dtype=torch.int32, device=device)

    for b, s in enumerate(ctx.seq_states):
        new_pos = s.seq_len
        # decode 的第一个 token 会写到当前位置 new_pos；
        # 当 prompt 长度恰好落在 block 边界上时，需要先为这个位置补足 block。
        s.ensure_blocks_for(new_pos + 1)
        sl[b] = new_pos + 1
        pos[b, 0] = new_pos
        phys[b] = s.block_table[new_pos // s.block_size]
        slot[b] = new_pos % s.block_size
        n = len(s.block_table)
        if n > 0:
            # 仅在初始化时做一次 CPU→GPU 拷贝
            bt[b, :n].copy_(torch.tensor(s.block_table, dtype=torch.int32))

    ctx.decode_block_table = bt
    ctx.decode_seq_lens = sl
    ctx.decode_phys_blocks = phys
    ctx.decode_slot_offsets = slot
    ctx._preallocated_bt = bt
    ctx._preallocated_sl = sl
    ctx._preallocated_pos = pos
    ctx._preallocated_phys = phys
    ctx._preallocated_slot = slot
    ctx._preallocated_bt_len = [len(s.block_table) for s in ctx.seq_states]
    ctx._preallocated_bt_cap = cap
    return pos


def _refresh_block_table(
    ctx: PagedAttentionContext,
    bsz: int,
    device: str,
) -> None:
    """
    在 ensure_blocks_for 之后调用：若有序列分配了新物理块，
    则只更新新增的槽位，而不重建整个 tensor。
    """
    for b, s in enumerate(ctx.seq_states):
        n     = len(s.block_table)
        old_n = ctx._preallocated_bt_len[b]
        if n <= old_n:
            continue

        # 需要扩容（约每 block_size 步发生一次）
        if n > ctx._preallocated_bt_cap:
            new_cap = n + 8
            new_bt  = torch.zeros(bsz, new_cap, dtype=torch.int32, device=device)
            new_bt[:, :ctx._preallocated_bt_cap].copy_(ctx._preallocated_bt)
            ctx._preallocated_bt      = new_bt
            ctx._preallocated_bt_cap  = new_cap
            ctx.decode_block_table    = new_bt

        # 只写新增的物理块编号（通常只有 1 个）
        for i in range(old_n, n):
            ctx._preallocated_bt[b, i] = s.block_table[i]
        ctx._preallocated_bt_len[b] = n


def _refresh_decode_step_metadata(
    ctx: PagedAttentionContext,
    bsz: int,
    device: str,
) -> None:
    """
    decode 每步调用：按需刷新 block_table，并更新本步写入的物理块与块内偏移。
    """
    _refresh_block_table(ctx, bsz, device)
    for b, s in enumerate(ctx.seq_states):
        new_pos = s.seq_len
        ctx.decode_phys_blocks[b] = s.block_table[new_pos // s.block_size]
        ctx.decode_slot_offsets[b] = new_pos % s.block_size


def _build_decode_metadata(
    ctx: PagedAttentionContext,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    block_rows = []
    seq_lens = []
    position_ids = []
    phys_blocks = []
    slot_offsets = []

    for state in ctx.seq_states:
        state.ensure_blocks_for(state.seq_len + 1)
    max_blocks = max(len(state.block_table) for state in ctx.seq_states)
    max_blocks = max(max_blocks, 1)

    for state in ctx.seq_states:
        padded_row = state.block_table + [0] * (max_blocks - len(state.block_table))
        block_rows.append(padded_row)
        new_pos = state.seq_len
        seq_lens.append(new_pos + 1)
        position_ids.append([new_pos])
        phys_blocks.append(state.block_table[new_pos // state.block_size])
        slot_offsets.append(new_pos % state.block_size)

    block_table = torch.tensor(block_rows, dtype=torch.int32, device=DEVICE)
    seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    position_ids_tensor = torch.tensor(position_ids, dtype=torch.long, device=DEVICE)
    phys_blocks_tensor = torch.tensor(phys_blocks, dtype=torch.int32, device=DEVICE)
    slot_offsets_tensor = torch.tensor(slot_offsets, dtype=torch.int32, device=DEVICE)
    return (
        block_table,
        seq_lens_tensor,
        position_ids_tensor,
        phys_blocks_tensor,
        slot_offsets_tensor,
    )


def _eos_token_ids(tokenizer) -> set[int]:
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        return set()
    if isinstance(eos_token_id, int):
        return {eos_token_id}
    return set(eos_token_id)


@torch.no_grad()
def infer_batch(
    tokenizer,
    model,
    prompts: list[str],
    ctx: PagedAttentionContext,
    *,
    stream_output: bool = False,
    apply_chat_template: bool = True,
    return_output_text: bool = True,
    token_cache: HFTokenCache | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
    use_cuda_graph: bool = False,
) -> list[dict]:
    bsz = len(prompts)
    token_cache = token_cache or HFTokenCache(tokenizer)
    cache_entries = [
        token_cache.encode_prompt(
            prompt,
            apply_chat_template=apply_chat_template,
        )
        for prompt in prompts
    ]
    inputs, prompt_lens = token_cache.build_batch(cache_entries, device=DEVICE)
    input_ids = inputs["input_ids"]
    attn_mask = inputs["attention_mask"]

    ctx.reset_for_batch(bsz)
    ctx.prompt_lens = prompt_lens
    for b in range(bsz):
        ctx.seq_states[b].ensure_blocks_for(prompt_lens[b])

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    ctx.is_prefill = True
    out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
    logits = out.logits

    for b in range(bsz):
        ctx.seq_states[b].seq_len = prompt_lens[b]

    # ── KV Cache 压缩（可选）───────────────────────────────────────────────
    # 在 prefill 完成后对超长序列丢弃最不重要的 KV，以降低 decode 阶段内存与延迟。
    if (ctx.kv_compressor is not None
            and ctx.kv_compressor.should_compress(prompt_lens)):
        prompt_lens = ctx.kv_compressor.compress(
            prompt_lens,
            ctx.seq_states,
            ctx.kv_pool,
            ctx.allocator,
        )

    next_tokens = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    first_token_time = time.perf_counter()
    generated_ids = [[t.item()] for t in next_tokens]

    if stream_output:
        print("\n[流式输出]")
        for b in range(bsz):
            tok_str = tokenizer.decode([next_tokens[b].item()], skip_special_tokens=True)
            print(f"  [seq{b}] {tok_str}", end="", flush=True)

    ctx.is_prefill = False
    eos_token_ids = _eos_token_ids(tokenizer)
    finished = [False] * bsz

    # ── 预分配 decode 元数据张量，避免每步 torch.tensor(python_list, device=GPU) ──
    pos_ids = _init_preallocated_metadata(ctx, bsz, DEVICE)

    # ── CUDA graph 录制（可选）────────────────────────────────────────────
    graph_runner: DecodeGraphRunner | None = None
    if use_cuda_graph:
        # 先预留足够的 block_table 容量，避免录制后 tensor 被 resize
        ensure_fixed_bt_capacity(ctx, bsz, DEVICE, extra_tokens=max_new_tokens)
        graph_runner = DecodeGraphRunner(model, ctx, bsz, DEVICE)
        graph_runner.capture()

    for _ in range(max_new_tokens - 1):
        if all(finished):
            break

        for b in range(bsz):
            if not finished[b]:
                ctx.seq_states[b].ensure_blocks_for(ctx.seq_states[b].seq_len + 1)

        _refresh_decode_step_metadata(ctx, bsz, DEVICE)

        if graph_runner is not None:
            logits = graph_runner.step(next_tokens, pos_ids)
        else:
            out = model(input_ids=next_tokens, position_ids=pos_ids, use_cache=False)
            logits = out.logits

        for b in range(bsz):
            if not finished[b]:
                ctx.seq_states[b].seq_len += 1

        next_tokens = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        for b in range(bsz):
            if finished[b]:
                continue
            tok = next_tokens[b].item()
            generated_ids[b].append(tok)
            if stream_output:
                tok_str = tokenizer.decode([tok], skip_special_tokens=True)
                print(f"  [seq{b}] {tok_str}", end="", flush=True)
            if tok in eos_token_ids:
                finished[b] = True

        # 仅推进仍在生成的序列，避免 EOS 序列的元数据继续前进。
        active_ids = [b for b, done in enumerate(finished) if not done]
        if active_ids:
            active_idx = torch.tensor(active_ids, dtype=torch.long, device=DEVICE)
            ctx._preallocated_sl.index_add_(
                0,
                active_idx,
                torch.ones(len(active_ids), dtype=ctx._preallocated_sl.dtype, device=DEVICE),
            )
            pos_ids.index_add_(
                0,
                active_idx,
                torch.ones((len(active_ids), 1), dtype=pos_ids.dtype, device=DEVICE),
            )

    if stream_output:
        print()

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    ctx.decode_block_table = None
    ctx.decode_seq_lens = None
    ctx.decode_phys_blocks = None
    ctx.decode_slot_offsets = None

    total_ms = (t_end - t_start) * 1000
    ttft_ms = (first_token_time - t_start) * 1000

    results = []
    for b in range(bsz):
        output_len = len(generated_ids[b])
        phase_metrics = _phase_metrics(
            input_tokens=prompt_lens[b],
            output_tokens=output_len,
            prefill_ms=ttft_ms,
            total_ms=total_ms,
        )
        results.append({
            "prompt": prompts[b],
            "output": tokenizer.decode(generated_ids[b], skip_special_tokens=True) if return_output_text else "",
            "input_tokens": prompt_lens[b],
            "output_tokens": output_len,
            "total_latency_ms": round(total_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "throughput_tps": round(output_len / total_ms * 1000, 2),
            **phase_metrics,
        })
    return results


@torch.no_grad()
def infer_single(
    tokenizer,
    model,
    prompt: str,
    ctx: PagedAttentionContext,
    *,
    stream_output: bool = False,
    apply_chat_template: bool = True,
    return_output_text: bool = True,
    token_cache: HFTokenCache | None = None,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    """单条推理，infer_batch 的包装。"""
    return infer_batch(
        tokenizer,
        model,
        [prompt],
        ctx,
        stream_output=stream_output,
        apply_chat_template=apply_chat_template,
        return_output_text=return_output_text,
        token_cache=token_cache,
        max_new_tokens=max_new_tokens,
    )[0]
