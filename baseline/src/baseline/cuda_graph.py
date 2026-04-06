#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DecodeGraphRunner — CUDA graph 录制与回放，用于加速 decode 阶段。

原理
----
decode 循环每步调用 model(input_ids, position_ids, use_cache=False)，
会触发数百次 CUDA kernel launch。通过 CUDA graph 将整步 forward 录制为
一张静态图，回放时仅需 1 次 API 调用，大幅消除 CPU launch overhead。

兼容条件（由上层保证）
----------------------
1. ctx.is_prefill = False，且预分配元数据（decode_block_table, decode_seq_lens）已初始化
2. attention 的 decode KV write 已换成纯 CUDA tensor ops（见 attention.py）
3. block_table tensor 容量在 decode 期间不会 resize（见 ensure_fixed_bt_capacity）

使用方式
--------
    runner = DecodeGraphRunner(model, ctx, bsz, device)
    runner.capture()          # warmup + 录制

    # decode loop
    logits = runner.step(next_tokens, pos_ids)  # 替代 model(...)
"""

import torch

from .attention import PagedAttentionContext


# decode 期间每条序列最多写入的额外 token 数（用于预分配足够的块表容量）
_CAPTURE_WARMUP_STEPS = 3


def ensure_fixed_bt_capacity(
    ctx: PagedAttentionContext,
    bsz: int,
    device: str,
    extra_tokens: int = 512,
) -> None:
    """
    将 block_table 扩容到足够大的固定容量，避免 decode 期间 tensor resize 破坏 CUDA graph。
    仅扩容，不改变已有数据。

    extra_tokens: 预留给 decode 阶段新生成 token 的额外空间（按最坏情况估算）。
    """
    pool = ctx.kv_pool
    # 计算需要的最大块数
    max_current = max(len(s.block_table) for s in ctx.seq_states)
    extra_blocks = (extra_tokens + pool.block_size - 1) // pool.block_size
    target_cap = max_current + extra_blocks + 4  # +4 margin

    if target_cap <= ctx._preallocated_bt_cap:
        return  # 已经够大

    new_bt = torch.zeros(bsz, target_cap, dtype=torch.int32, device=device)
    new_bt[:, :ctx._preallocated_bt_cap].copy_(ctx._preallocated_bt)
    ctx._preallocated_bt     = new_bt
    ctx._preallocated_bt_cap = target_cap
    ctx.decode_block_table   = new_bt


class DecodeGraphRunner:
    """
    录制并回放 decode 阶段的 CUDA graph。

    capture() 完成后，用 step() 替代裸 model() 调用：
        logits = runner.step(next_tokens, pos_ids)
    """

    def __init__(
        self,
        model,
        ctx: PagedAttentionContext,
        bsz: int,
        device: str,
    ):
        self._model  = model
        self._ctx    = ctx
        self._bsz    = bsz
        self._device = device
        self._graph  = None
        # 静态 I/O tensor（graph capture 期间分配，replay 时复用同一内存地址）
        self._g_input_ids: torch.Tensor | None = None
        self._g_pos_ids:   torch.Tensor | None = None
        self._g_logits:    torch.Tensor | None = None  # output 引用

    # ------------------------------------------------------------------
    def capture(self) -> None:
        """
        Warmup（3 步）+ CUDA graph 录制（1 步）。

        warmup 会临时修改 KV cache 和 seq_lens，但不影响正确性：
        - seq_lens 在结束后恢复到 capture 前的值
        - KV cache 在 capture 前几步写入的 "garbage" 位于 prompt_len..prompt_len+k，
          这些位置将在正式 decode 的前几步被真实 K/V 覆盖，不影响输出
        """
        assert not self._ctx.is_prefill, "CUDA graph 只能在 decode 阶段录制"
        assert self._ctx.decode_seq_lens is not None, \
            "请先调用 _init_preallocated_metadata()"

        sl_before = self._ctx.decode_seq_lens.clone()   # 保存 seq_lens
        bt_before = self._ctx.decode_block_table.clone()

        # ── 静态 input tensor（capture 期间分配，replay 时原地更新）──────
        self._g_input_ids = torch.zeros(
            self._bsz, 1, dtype=torch.long, device=self._device
        )
        self._g_pos_ids = torch.zeros(
            self._bsz, 1, dtype=torch.long, device=self._device
        )

        # ── Warmup：触发 Triton autotune / CUDA JIT，填充算子缓存 ──────
        for _ in range(_CAPTURE_WARMUP_STEPS):
            with torch.no_grad():
                self._model(
                    input_ids=self._g_input_ids,
                    position_ids=self._g_pos_ids,
                    use_cache=False,
                )
            self._ctx._preallocated_sl.add_(1)

        # 恢复 seq_lens（KV cache 的 garbage 位于未来位置，decode 时自动覆盖）
        self._ctx.decode_seq_lens.copy_(sl_before)
        self._ctx.decode_block_table.copy_(bt_before)
        torch.cuda.synchronize()

        # ── 录制 ──────────────────────────────────────────────────────
        self._graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(self._graph):
            _out = self._model(
                input_ids=self._g_input_ids,
                position_ids=self._g_pos_ids,
                use_cache=False,
            )
        self._g_logits = _out.logits  # 保持对 output tensor 的引用

        # 录制完成后同样恢复
        self._ctx.decode_seq_lens.copy_(sl_before)
        self._ctx.decode_block_table.copy_(bt_before)
        torch.cuda.synchronize()

        print(
            f"[CUDA graph] 录制完成（bsz={self._bsz}，"
            f"seq_lens={sl_before.tolist()}）"
        )

    # ------------------------------------------------------------------
    def step(
        self,
        input_ids: torch.Tensor,   # [bsz, 1]  int64
        pos_ids:   torch.Tensor,   # [bsz, 1]  int64
    ) -> torch.Tensor:
        """
        原地更新静态 tensor，replay graph，返回 logits。
        调用方负责：
          1. 在调用 step() 前更新 ctx.decode_block_table / ctx.decode_seq_lens
          2. 在 step() 返回后对 ctx._preallocated_sl.add_(1)
        """
        self._g_input_ids.copy_(input_ids)
        self._g_pos_ids.copy_(pos_ids)
        self._graph.replay()
        return self._g_logits

    @property
    def is_ready(self) -> bool:
        return self._graph is not None
