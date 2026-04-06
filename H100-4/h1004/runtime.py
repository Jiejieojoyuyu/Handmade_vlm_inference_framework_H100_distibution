from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from transformers.activations import ACT2FN

from .config import AppConfig
from .distributed import ParallelContext
from .kv_compress import KVCompressionController
from .metrics import RuntimeProfiler
from .paged_kv import PagedKVCache, estimate_num_blocks
from .rope import RotaryEmbedding, apply_rotary_pos_emb
from .token_cache import TokenCache
from .tp_layers import (
    ColumnParallelLinear,
    HeadDimRMSNorm,
    OffsetHeadDimRMSNorm,
    OffsetRMSNorm,
    RMSNorm,
    RowParallelLinear,
    VocabParallelEmbedding,
    VocabParallelLMHead,
    split_vocab_range,
)
from .triton_ops import paged_attn_decode, repeat_kv
from .weights import SafetensorIndex, split_even


class UnsupportedModelArchitectureError(RuntimeError):
    """Raised when the checkpoint architecture is outside the current runtime scope."""


def resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"不支持的 dtype: {name}")
    return mapping[name]


@dataclass(slots=True)
class RuntimeSpec:
    model_type: str
    checkpoint_model_type: str
    tp_size: int
    ep_size: int
    tp_rank: int
    ep_rank: int
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    q_head_start: int
    q_head_end: int
    kv_head_start: int
    kv_head_end: int
    local_num_heads: int
    local_num_kv_heads: int
    local_q_to_kv: list[int]
    head_dim: int
    rms_norm_eps: float
    hidden_act: str
    tie_word_embeddings: bool
    attention_bias: bool
    qk_norm: bool
    q_proj_has_gate: bool
    rms_norm_has_offset: bool
    layer_types: list[str]
    sliding_window: int | None
    kv_layer_map: list[int | None]
    num_full_attention_layers: int
    is_moe: bool = False
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    expert_start: int = 0
    expert_end: int = 0
    local_num_experts: int = 0
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    local_linear_num_key_heads: int = 0
    local_linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel_dim: int = 0

    @classmethod
    def from_hf_config(
        cls,
        hf_config,
        *,
        tp_size: int,
        tp_rank: int,
        ep_size: int = 1,
        ep_rank: int = 0,
    ) -> "RuntimeSpec":
        checkpoint_model_type = getattr(hf_config, "checkpoint_model_type", hf_config.model_type)
        model_type = hf_config.model_type
        num_heads = hf_config.num_attention_heads
        num_kv_heads = getattr(hf_config, "num_key_value_heads", num_heads)
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_attention_heads={num_heads} 不能整除 num_key_value_heads={num_kv_heads}")
        if num_heads % tp_size != 0:
            raise ValueError(f"num_attention_heads={num_heads} 不能被 tp_size={tp_size} 整除")
        layer_types = list(getattr(hf_config, "layer_types", ["full_attention"] * hf_config.num_hidden_layers))
        if len(layer_types) != hf_config.num_hidden_layers:
            raise ValueError("layer_types 长度必须等于 num_hidden_layers")

        kv_layer_map: list[int | None] = []
        kv_layer_idx = 0
        for layer_type in layer_types:
            if layer_type in {"full_attention", "sliding_attention"}:
                kv_layer_map.append(kv_layer_idx)
                kv_layer_idx += 1
            elif layer_type == "linear_attention":
                kv_layer_map.append(None)
            else:
                raise UnsupportedModelArchitectureError(f"当前 runtime 不支持 attention_type={layer_type}")

        is_moe = model_type.startswith("qwen3_5_moe")
        q_head_start, q_head_end = split_even(num_heads, rank=tp_rank, world_size=tp_size)
        q_heads_per_kv = num_heads // num_kv_heads
        kv_head_start = q_head_start // q_heads_per_kv
        kv_head_end = (q_head_end - 1) // q_heads_per_kv + 1
        local_q_to_kv = [
            (head_idx // q_heads_per_kv) - kv_head_start
            for head_idx in range(q_head_start, q_head_end)
        ]
        num_experts = int(getattr(hf_config, "num_experts", 0) or 0)
        expert_start, expert_end = split_even(max(num_experts, 1), ep_rank, ep_size)
        if num_experts == 0:
            expert_start = 0
            expert_end = 0
        linear_num_key_heads = int(getattr(hf_config, "linear_num_key_heads", 0) or 0)
        linear_num_value_heads = int(getattr(hf_config, "linear_num_value_heads", 0) or 0)
        if linear_num_key_heads:
            if linear_num_key_heads % tp_size != 0:
                raise ValueError(f"linear_num_key_heads={linear_num_key_heads} 不能被 tp_size={tp_size} 整除")
            if linear_num_value_heads % tp_size != 0:
                raise ValueError(
                    f"linear_num_value_heads={linear_num_value_heads} 不能被 tp_size={tp_size} 整除"
                )

        return cls(
            model_type=model_type,
            checkpoint_model_type=checkpoint_model_type,
            tp_size=tp_size,
            ep_size=ep_size,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            intermediate_size=getattr(
                hf_config,
                "intermediate_size",
                getattr(hf_config, "moe_intermediate_size", 0),
            ),
            num_layers=hf_config.num_hidden_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            q_head_start=q_head_start,
            q_head_end=q_head_end,
            kv_head_start=kv_head_start,
            kv_head_end=kv_head_end,
            local_num_heads=q_head_end - q_head_start,
            local_num_kv_heads=kv_head_end - kv_head_start,
            local_q_to_kv=local_q_to_kv,
            head_dim=getattr(hf_config, "head_dim", hf_config.hidden_size // num_heads),
            rms_norm_eps=hf_config.rms_norm_eps,
            hidden_act=hf_config.hidden_act,
            tie_word_embeddings=getattr(hf_config, "tie_word_embeddings", False),
            attention_bias=bool(getattr(hf_config, "attention_bias", False)),
            qk_norm=model_type.startswith("qwen3"),
            q_proj_has_gate=is_moe,
            rms_norm_has_offset=is_moe,
            layer_types=layer_types,
            sliding_window=getattr(hf_config, "sliding_window", None),
            kv_layer_map=kv_layer_map,
            num_full_attention_layers=kv_layer_idx,
            is_moe=is_moe,
            moe_intermediate_size=int(getattr(hf_config, "moe_intermediate_size", 0) or 0),
            shared_expert_intermediate_size=int(
                getattr(hf_config, "shared_expert_intermediate_size", 0) or 0
            ),
            num_experts=num_experts,
            num_experts_per_tok=int(getattr(hf_config, "num_experts_per_tok", 0) or 0),
            expert_start=expert_start,
            expert_end=expert_end,
            local_num_experts=max(expert_end - expert_start, 0),
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            local_linear_num_key_heads=linear_num_key_heads // tp_size if linear_num_key_heads else 0,
            local_linear_num_value_heads=linear_num_value_heads // tp_size if linear_num_value_heads else 0,
            linear_key_head_dim=int(getattr(hf_config, "linear_key_head_dim", 0) or 0),
            linear_value_head_dim=int(getattr(hf_config, "linear_value_head_dim", 0) or 0),
            linear_conv_kernel_dim=int(getattr(hf_config, "linear_conv_kernel_dim", 0) or 0),
        )


class ParallelMLP:
    def __init__(
        self,
        *,
        gate_proj: ColumnParallelLinear,
        up_proj: ColumnParallelLinear,
        down_proj: RowParallelLinear,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ):
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.act_fn = act_fn

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        return self.down_proj(self.act_fn(gate) * up)


class GatedRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(dtype=input_dtype)


def l2norm(x: torch.Tensor, *, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for idx in range(1, chunk_size):
        row = attn[..., idx, :idx].clone()
        sub = attn[..., :idx, :idx].clone()
        attn[..., idx, :idx] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for idx in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, idx], key[:, :, idx], value[:, :, idx]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, idx]).masked_fill_(mask, 0)
        v_prime = k_cumdecay[:, :, idx] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, idx, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, idx] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, idx, -1, None, None].exp()
            + (k_i * (g[:, :, idx, -1, None] - g[:, :, idx]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for idx in range(sequence_length):
        q_t = query[:, :, idx]
        k_t = key[:, :, idx]
        v_t = value[:, :, idx]
        g_t = g[:, :, idx].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, idx].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, idx] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class ParallelExperts(nn.Module):
    def __init__(
        self,
        *,
        gate_up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        expert_start: int,
        parallel_ctx: ParallelContext,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
    ):
        super().__init__()
        self.gate_up_proj = nn.Parameter(gate_up_proj, requires_grad=False)
        self.down_proj = nn.Parameter(down_proj, requires_grad=False)
        self.expert_start = expert_start
        self.expert_end = expert_start + gate_up_proj.shape[0]
        self.parallel_ctx = parallel_ctx
        self.act_fn = act_fn
        self.num_experts = gate_up_proj.shape[0]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        profiler: RuntimeProfiler | None = None,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        t0 = time.perf_counter()
        if self.num_experts > 0:
            num_tokens, top_k = top_k_index.shape
            flat_experts = top_k_index.reshape(-1)
            flat_tokens = torch.arange(num_tokens, device=hidden_states.device).repeat_interleave(top_k)
            flat_weights = top_k_weights.reshape(-1)
            local_mask = (flat_experts >= self.expert_start) & (flat_experts < self.expert_end)
            if local_mask.any():
                local_tokens = flat_tokens[local_mask]
                local_experts = flat_experts[local_mask] - self.expert_start
                local_weights = flat_weights[local_mask]
                order = torch.argsort(local_experts)
                local_tokens = local_tokens.index_select(0, order)
                local_experts = local_experts.index_select(0, order)
                local_weights = local_weights.index_select(0, order)
                unique_experts, counts = torch.unique_consecutive(local_experts, return_counts=True)

                cursor = 0
                for local_expert, count in zip(unique_experts.tolist(), counts.tolist()):
                    token_idx = local_tokens[cursor : cursor + count]
                    current_state = hidden_states.index_select(0, token_idx)
                    gate, up = F.linear(current_state, self.gate_up_proj[local_expert]).chunk(2, dim=-1)
                    current_hidden_states = self.act_fn(gate) * up
                    current_hidden_states = F.linear(current_hidden_states, self.down_proj[local_expert])
                    current_hidden_states = current_hidden_states * local_weights[
                        cursor : cursor + count
                    ].unsqueeze(-1).to(current_hidden_states.dtype)
                    final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
                    cursor += count
        if profiler is not None:
            profiler.add("expert_dispatch_ms", (time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        self.parallel_ctx.ep_all_reduce_sum_(final_hidden_states)
        if profiler is not None:
            profiler.add("ep_comm_ms", (time.perf_counter() - t1) * 1000.0)
        return final_hidden_states


class ParallelSparseMoeBlock(nn.Module):
    def __init__(
        self,
        *,
        router_weight: torch.Tensor,
        experts: ParallelExperts,
        shared_expert: ParallelMLP,
        shared_expert_gate: torch.Tensor,
        top_k: int,
    ):
        super().__init__()
        self.router_weight = nn.Parameter(router_weight, requires_grad=False)
        self.experts = experts
        self.shared_expert = shared_expert
        self.shared_expert_gate = nn.Parameter(shared_expert_gate, requires_grad=False)
        self.top_k = top_k

    def forward(self, hidden_states: torch.Tensor, profiler: RuntimeProfiler | None = None) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_reshaped = hidden_states.reshape(-1, hidden_dim)
        router_logits = F.linear(hidden_states_reshaped, self.router_weight).float()
        router_probs = torch.softmax(router_logits, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        expert_output = self.experts(
            hidden_states_reshaped,
            router_indices,
            router_top_value,
            profiler=profiler,
        )
        shared_expert_output = self.shared_expert(hidden_states_reshaped)
        shared_gate = torch.sigmoid(F.linear(hidden_states_reshaped, self.shared_expert_gate))
        shared_expert_output = shared_gate.to(shared_expert_output.dtype) * shared_expert_output
        expert_output = expert_output + shared_expert_output
        return expert_output.reshape(batch_size, sequence_length, hidden_dim)


class ParallelGatedDeltaNet(nn.Module):
    def __init__(
        self,
        *,
        spec: RuntimeSpec,
        parallel_ctx: ParallelContext,
        in_proj_qkv: torch.Tensor,
        in_proj_z: torch.Tensor,
        in_proj_b: torch.Tensor,
        in_proj_a: torch.Tensor,
        conv1d_weight: torch.Tensor,
        dt_bias: torch.Tensor,
        a_log: torch.Tensor,
        norm_weight: torch.Tensor,
        out_proj: torch.Tensor,
    ):
        super().__init__()
        self.parallel_ctx = parallel_ctx
        self.hidden_size = spec.hidden_size
        self.num_v_heads = spec.local_linear_num_value_heads
        self.num_k_heads = spec.local_linear_num_key_heads
        self.head_k_dim = spec.linear_key_head_dim
        self.head_v_dim = spec.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = spec.linear_conv_kernel_dim

        self.in_proj_qkv = ColumnParallelLinear(in_proj_qkv)
        self.in_proj_z = ColumnParallelLinear(in_proj_z)
        self.in_proj_b = ColumnParallelLinear(in_proj_b)
        self.in_proj_a = ColumnParallelLinear(in_proj_a)
        self.conv1d_weight = nn.Parameter(conv1d_weight, requires_grad=False)
        self.dt_bias = nn.Parameter(dt_bias, requires_grad=False)
        self.a_log = nn.Parameter(a_log, requires_grad=False)
        self.norm = GatedRMSNorm(norm_weight, eps=spec.rms_norm_eps)
        self.out_proj = RowParallelLinear(out_proj, parallel_ctx=parallel_ctx)

    @property
    def conv_state_len(self) -> int:
        return max(self.conv_kernel_size - 1, 0)

    def _depthwise_conv(
        self,
        x: torch.Tensor,
        prev_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.conv_state_len == 0:
            out = F.conv1d(
                x.to(dtype=self.conv1d_weight.dtype),
                self.conv1d_weight,
                bias=None,
                padding=0,
                groups=self.conv_dim,
            )
            return F.silu(out).to(dtype=x.dtype), None

        if prev_state is None:
            prev_state = torch.zeros(
                x.shape[0],
                self.conv_dim,
                self.conv_state_len,
                dtype=x.dtype,
                device=x.device,
            )
        conv_input = torch.cat([prev_state.to(dtype=x.dtype), x], dim=-1)
        out = F.conv1d(
            conv_input.to(dtype=self.conv1d_weight.dtype),
            self.conv1d_weight,
            bias=None,
            padding=0,
            groups=self.conv_dim,
        )
        out = F.silu(out[:, :, -x.shape[-1] :]).to(dtype=x.dtype)
        next_state = conv_input[:, :, -self.conv_state_len :].contiguous()
        return out, next_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        prev_conv_state: torch.Tensor | None,
        prev_recurrent_state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states).reshape(batch_size, seq_len, self.num_v_heads)
        a = self.in_proj_a(hidden_states).reshape(batch_size, seq_len, self.num_v_heads)
        mixed_qkv, next_conv_state = self._depthwise_conv(mixed_qkv, prev_conv_state)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        beta = torch.sigmoid(b)
        g = -self.a_log.float().view(1, 1, -1).exp() * F.softplus(
            a.float() + self.dt_bias.float().view(1, 1, -1)
        )

        if self.num_v_heads // self.num_k_heads > 1:
            repeat_factor = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(repeat_factor, dim=2)
            key = key.repeat_interleave(repeat_factor, dim=2)

        if seq_len == 1:
            core_attn_out, next_recurrent_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                initial_state=prev_recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, next_recurrent_state = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                initial_state=prev_recurrent_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        output = self.out_proj(core_attn_out)
        return output, next_conv_state, next_recurrent_state


@dataclass(slots=True)
class LayerModules:
    input_layernorm: nn.Module
    post_attention_layernorm: nn.Module
    mlp: nn.Module | ParallelMLP
    attention_type: str
    sliding_window: int | None
    q_proj: ColumnParallelLinear | None = None
    k_proj: ColumnParallelLinear | None = None
    v_proj: ColumnParallelLinear | None = None
    o_proj: RowParallelLinear | None = None
    q_norm: nn.Module | None = None
    k_norm: nn.Module | None = None
    linear_attn: ParallelGatedDeltaNet | None = None


class LinearAttentionCachePool:
    def __init__(self, *, max_slots: int, num_layers: int):
        self.conv_states: list[list[torch.Tensor | None]] = [
            [None for _ in range(num_layers)] for _ in range(max_slots)
        ]
        self.recurrent_states: list[list[torch.Tensor | None]] = [
            [None for _ in range(num_layers)] for _ in range(max_slots)
        ]

    def reset_slot(self, slot_id: int) -> None:
        for layer_idx in range(len(self.conv_states[slot_id])):
            self.conv_states[slot_id][layer_idx] = None
            self.recurrent_states[slot_id][layer_idx] = None


class QwenRuntime:
    def __init__(self, app_config: AppConfig, parallel_ctx: ParallelContext):
        self.app_config = app_config
        self.parallel_ctx = parallel_ctx
        self.dtype = resolve_dtype(app_config.model.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            app_config.model.path,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.hf_config = load_runtime_config(app_config.model.path)
        if app_config.model.max_position_embeddings_override is not None:
            self.hf_config.max_position_embeddings = app_config.model.max_position_embeddings_override
        self.spec = RuntimeSpec.from_hf_config(
            self.hf_config,
            tp_size=parallel_ctx.tp_size,
            tp_rank=parallel_ctx.tp_rank,
            ep_size=parallel_ctx.ep_size,
            ep_rank=parallel_ctx.ep_rank,
        )
        self.profiler = RuntimeProfiler(parallel_ctx.device)
        self.profiler.reset()
        self.local_q_to_kv = torch.tensor(
            self.spec.local_q_to_kv,
            dtype=torch.long,
            device=parallel_ctx.device,
        )
        self.weights = SafetensorIndex(app_config.model.path)
        self.model_prefix = self._resolve_model_prefix()
        self.rotary_emb = RotaryEmbedding(self.hf_config, device=parallel_ctx.device)
        self.token_cache = TokenCache(self.tokenizer)
        self.embed_tokens, self.lm_head, self.final_norm, self.layers = self._build_modules()

        num_blocks = app_config.kv_cache.num_blocks
        kv_layers_for_alloc = max(self.spec.num_full_attention_layers, 1)
        if num_blocks is None:
            num_blocks = estimate_num_blocks(
                device=parallel_ctx.device,
                num_layers=kv_layers_for_alloc,
                local_num_kv_heads=self.spec.local_num_kv_heads,
                head_dim=self.spec.head_dim,
                block_size=app_config.kv_cache.block_size,
                dtype=self.dtype,
                gpu_memory_utilization=app_config.kv_cache.gpu_memory_utilization,
                reserve_workspace_gb=app_config.kv_cache.reserve_workspace_gb,
            )
        self.kv_cache = PagedKVCache(
            num_layers=kv_layers_for_alloc,
            num_blocks=num_blocks,
            local_num_kv_heads=self.spec.local_num_kv_heads,
            head_dim=self.spec.head_dim,
            block_size=app_config.kv_cache.block_size,
            max_slots=app_config.scheduler.max_batch_size,
            dtype=self.dtype,
            device=parallel_ctx.device,
        )
        self.linear_cache = (
            LinearAttentionCachePool(
                max_slots=app_config.scheduler.max_batch_size,
                num_layers=self.spec.num_layers,
            )
            if any(layer_type == "linear_attention" for layer_type in self.spec.layer_types)
            else None
        )

        compression_cfg = app_config.kv_cache.compression
        self.kv_compressor = (
            KVCompressionController(
                max_seq_len=compression_cfg.max_seq_len,
                budget=compression_cfg.budget,
                sink_size=compression_cfg.sink_size,
                recent_size=compression_cfg.recent_size,
                check_interval=compression_cfg.decode_check_interval,
            )
            if compression_cfg.enable
            else None
        )
        eos_token_ids: set[int] = set()
        for candidate in (self.tokenizer.eos_token_id, getattr(self.hf_config, "eos_token_id", None)):
            if isinstance(candidate, int):
                eos_token_ids.add(candidate)
            elif isinstance(candidate, (list, tuple, set)):
                eos_token_ids.update(int(item) for item in candidate)
        self.eos_token_ids = eos_token_ids

    def _resolve_model_prefix(self) -> str:
        candidates = [
            "model.language_model",
            "model",
            "language_model",
            "",
        ]
        for prefix in candidates:
            probe = self._name_with_prefix(prefix, "embed_tokens.weight")
            if probe in self.weights.weight_map:
                return prefix
        raise FileNotFoundError("未找到文本 embedding 权重，无法确定 checkpoint 文本 backbone 前缀")

    def _name_with_prefix(self, prefix: str, suffix: str) -> str:
        return f"{prefix}.{suffix}" if prefix else suffix

    def _weight_name(self, suffix: str) -> str:
        return self._name_with_prefix(self.model_prefix, suffix)

    def _resolve_first_existing_name(self, names: list[str]) -> str:
        for name in names:
            if name in self.weights.weight_map:
                return name
        raise KeyError(f"未找到权重: {names}")

    def _maybe_resolve_name(self, names: list[str]) -> str | None:
        for name in names:
            if name in self.weights.weight_map:
                return name
        return None

    def _build_modules(self):
        embed_weight, _ = self.weights.load_sharded(
            self._weight_name("embed_tokens.weight"),
            dim=0,
            rank=self.parallel_ctx.tp_rank,
            world_size=self.parallel_ctx.tp_size,
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        vocab_shard = split_vocab_range(self.spec.vocab_size, self.parallel_ctx.tp_rank, self.parallel_ctx.tp_size)
        embed_tokens = VocabParallelEmbedding(embed_weight, vocab_shard, self.parallel_ctx)

        norm_cls: type[nn.Module] = OffsetRMSNorm if self.spec.rms_norm_has_offset else RMSNorm
        head_norm_cls: type[nn.Module] = (
            OffsetHeadDimRMSNorm if self.spec.rms_norm_has_offset else HeadDimRMSNorm
        )

        final_norm = norm_cls(
            self._load_full(self._weight_name("norm.weight")),
            eps=self.spec.rms_norm_eps,
        )

        layers: list[LayerModules] = []
        for layer_idx in range(self.spec.num_layers):
            prefix = self._weight_name(f"layers.{layer_idx}")
            attention_type = self.spec.layer_types[layer_idx]
            mlp = self._build_mlp(prefix)
            layer = LayerModules(
                input_layernorm=norm_cls(
                    self._load_full(f"{prefix}.input_layernorm.weight"),
                    eps=self.spec.rms_norm_eps,
                ),
                post_attention_layernorm=norm_cls(
                    self._load_full(f"{prefix}.post_attention_layernorm.weight"),
                    eps=self.spec.rms_norm_eps,
                ),
                mlp=mlp,
                attention_type=attention_type,
                sliding_window=self.spec.sliding_window if attention_type == "sliding_attention" else None,
            )

            if attention_type == "linear_attention":
                layer.linear_attn = self._build_linear_attention(prefix)
            else:
                q_proj = ColumnParallelLinear(
                    self._load_shard(f"{prefix}.self_attn.q_proj.weight", dim=0),
                    self._load_optional_shard(f"{prefix}.self_attn.q_proj.bias", dim=0),
                )
                k_proj = ColumnParallelLinear(
                    self._load_kv_proj_shard(f"{prefix}.self_attn.k_proj.weight"),
                    self._load_optional_kv_proj_bias(f"{prefix}.self_attn.k_proj.bias"),
                )
                v_proj = ColumnParallelLinear(
                    self._load_kv_proj_shard(f"{prefix}.self_attn.v_proj.weight"),
                    self._load_optional_kv_proj_bias(f"{prefix}.self_attn.v_proj.bias"),
                )
                o_proj = RowParallelLinear(
                    self._load_shard(f"{prefix}.self_attn.o_proj.weight", dim=1),
                    parallel_ctx=self.parallel_ctx,
                    bias=self._load_optional_full(f"{prefix}.self_attn.o_proj.bias"),
                )
                q_norm = None
                k_norm = None
                if self.spec.qk_norm and f"{prefix}.self_attn.q_norm.weight" in self.weights.weight_map:
                    q_norm = head_norm_cls(
                        self._load_full(f"{prefix}.self_attn.q_norm.weight"),
                        eps=self.spec.rms_norm_eps,
                    )
                    k_norm = head_norm_cls(
                        self._load_full(f"{prefix}.self_attn.k_norm.weight"),
                        eps=self.spec.rms_norm_eps,
                    )
                layer.q_proj = q_proj
                layer.k_proj = k_proj
                layer.v_proj = v_proj
                layer.o_proj = o_proj
                layer.q_norm = q_norm
                layer.k_norm = k_norm

            layers.append(layer)

        lm_name = self._maybe_resolve_name(["lm_head.weight", self._weight_name("lm_head.weight")])
        if lm_name is not None:
            lm_weight = self._load_shard(lm_name, dim=0)
        else:
            lm_weight = embed_tokens.weight.data
        lm_head = VocabParallelLMHead(lm_weight, vocab_shard, self.parallel_ctx)
        return embed_tokens, lm_head, final_norm, layers

    def _build_mlp(self, prefix: str) -> nn.Module | ParallelMLP:
        if not self.spec.is_moe:
            return ParallelMLP(
                gate_proj=ColumnParallelLinear(self._load_shard(f"{prefix}.mlp.gate_proj.weight", dim=0)),
                up_proj=ColumnParallelLinear(self._load_shard(f"{prefix}.mlp.up_proj.weight", dim=0)),
                down_proj=RowParallelLinear(
                    self._load_shard(f"{prefix}.mlp.down_proj.weight", dim=1),
                    parallel_ctx=self.parallel_ctx,
                ),
                act_fn=ACT2FN[self.spec.hidden_act],
            )

        shared_expert = ParallelMLP(
            gate_proj=ColumnParallelLinear(self._load_shard(f"{prefix}.mlp.shared_expert.gate_proj.weight", dim=0)),
            up_proj=ColumnParallelLinear(self._load_shard(f"{prefix}.mlp.shared_expert.up_proj.weight", dim=0)),
            down_proj=RowParallelLinear(
                self._load_shard(f"{prefix}.mlp.shared_expert.down_proj.weight", dim=1),
                parallel_ctx=self.parallel_ctx,
            ),
            act_fn=ACT2FN[self.spec.hidden_act],
        )
        experts = ParallelExperts(
            gate_up_proj=self._load_moe_gate_up_shard(f"{prefix}.mlp.experts.gate_up_proj"),
            down_proj=self._load_moe_down_shard(f"{prefix}.mlp.experts.down_proj"),
            expert_start=self.spec.expert_start,
            parallel_ctx=self.parallel_ctx,
            act_fn=ACT2FN[self.spec.hidden_act],
        )
        return ParallelSparseMoeBlock(
            router_weight=self._load_full(f"{prefix}.mlp.gate.weight"),
            experts=experts,
            shared_expert=shared_expert,
            shared_expert_gate=self._load_full(f"{prefix}.mlp.shared_expert_gate.weight"),
            top_k=self.spec.num_experts_per_tok,
        )

    def _build_linear_attention(self, prefix: str) -> ParallelGatedDeltaNet:
        linear_prefix = f"{prefix}.linear_attn"
        return ParallelGatedDeltaNet(
            spec=self.spec,
            parallel_ctx=self.parallel_ctx,
            in_proj_qkv=self._load_linear_qkv_shard(f"{linear_prefix}.in_proj_qkv.weight"),
            in_proj_z=self._load_linear_value_proj_shard(f"{linear_prefix}.in_proj_z.weight"),
            in_proj_b=self._load_linear_head_proj_shard(f"{linear_prefix}.in_proj_b.weight"),
            in_proj_a=self._load_linear_head_proj_shard(f"{linear_prefix}.in_proj_a.weight"),
            conv1d_weight=self._load_linear_qkv_shard(f"{linear_prefix}.conv1d.weight", conv1d=True),
            dt_bias=self._load_linear_head_param_shard(f"{linear_prefix}.dt_bias"),
            a_log=self._load_linear_head_param_shard(f"{linear_prefix}.A_log"),
            norm_weight=self._load_full(f"{linear_prefix}.norm.weight"),
            out_proj=self._load_linear_out_proj_shard(f"{linear_prefix}.out_proj.weight"),
        )

    def _load_full(self, name: str) -> torch.Tensor:
        return self.weights.load_full(name, device=self.parallel_ctx.device, dtype=self.dtype)

    def _load_optional_full(self, name: str) -> torch.Tensor | None:
        if name not in self.weights.weight_map:
            return None
        return self._load_full(name)

    def _load_shard(self, name: str, *, dim: int) -> torch.Tensor:
        tensor, _ = self.weights.load_sharded(
            name,
            dim=dim,
            rank=self.parallel_ctx.tp_rank,
            world_size=self.parallel_ctx.tp_size,
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        return tensor

    def _load_optional_shard(self, name: str, *, dim: int) -> torch.Tensor | None:
        if name not in self.weights.weight_map:
            return None
        return self._load_shard(name, dim=dim)

    def _load_kv_proj_shard(self, name: str) -> torch.Tensor:
        start = self.spec.kv_head_start * self.spec.head_dim
        end = self.spec.kv_head_end * self.spec.head_dim
        return self.weights.load_slice(
            name,
            slices=(slice(start, end), slice(None)),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_optional_kv_proj_bias(self, name: str) -> torch.Tensor | None:
        if name not in self.weights.weight_map:
            return None
        start = self.spec.kv_head_start * self.spec.head_dim
        end = self.spec.kv_head_end * self.spec.head_dim
        return self.weights.load_slice(
            name,
            slices=(slice(start, end),),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_moe_gate_up_shard(self, name: str) -> torch.Tensor:
        intermediate = self.spec.moe_intermediate_size
        start, end = split_even(intermediate, self.parallel_ctx.tp_rank, self.parallel_ctx.tp_size)
        expert_slice = slice(self.spec.expert_start, self.spec.expert_end)
        gate = self.weights.load_slice(
            name,
            slices=(expert_slice, slice(start, end), slice(None)),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        up = self.weights.load_slice(
            name,
            slices=(expert_slice, slice(intermediate + start, intermediate + end), slice(None)),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        return torch.cat([gate, up], dim=1).contiguous()

    def _load_moe_down_shard(self, name: str) -> torch.Tensor:
        start, end = split_even(
            self.spec.moe_intermediate_size,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        return self.weights.load_slice(
            name,
            slices=(slice(self.spec.expert_start, self.spec.expert_end), slice(None), slice(start, end)),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_linear_qkv_shard(self, name: str, *, conv1d: bool = False) -> torch.Tensor:
        key_start, key_end = split_even(
            self.spec.linear_num_key_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        value_start, value_end = split_even(
            self.spec.linear_num_value_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        key_dim = self.spec.linear_num_key_heads * self.spec.linear_key_head_dim
        value_dim = self.spec.linear_num_value_heads * self.spec.linear_value_head_dim
        key_slice = slice(
            key_start * self.spec.linear_key_head_dim,
            key_end * self.spec.linear_key_head_dim,
        )
        value_slice = slice(
            value_start * self.spec.linear_value_head_dim,
            value_end * self.spec.linear_value_head_dim,
        )
        tail_slices: tuple[slice | int, ...]
        if conv1d:
            tail_slices = (slice(None), slice(None))
        else:
            tail_slices = (slice(None),)
        query = self.weights.load_slice(
            name,
            slices=(key_slice, *tail_slices),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        key = self.weights.load_slice(
            name,
            slices=(slice(key_dim + key_slice.start, key_dim + key_slice.stop), *tail_slices),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        value = self.weights.load_slice(
            name,
            slices=(slice(2 * key_dim + value_slice.start, 2 * key_dim + value_slice.stop), *tail_slices),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        )
        return torch.cat([query, key, value], dim=0).contiguous()

    def _load_linear_value_proj_shard(self, name: str) -> torch.Tensor:
        start, end = split_even(
            self.spec.linear_num_value_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        return self.weights.load_slice(
            name,
            slices=(
                slice(start * self.spec.linear_value_head_dim, end * self.spec.linear_value_head_dim),
                slice(None),
            ),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_linear_head_proj_shard(self, name: str) -> torch.Tensor:
        start, end = split_even(
            self.spec.linear_num_value_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        return self.weights.load_slice(
            name,
            slices=(slice(start, end), slice(None)),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_linear_head_param_shard(self, name: str) -> torch.Tensor:
        start, end = split_even(
            self.spec.linear_num_value_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        return self.weights.load_slice(
            name,
            slices=(slice(start, end),),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def _load_linear_out_proj_shard(self, name: str) -> torch.Tensor:
        start, end = split_even(
            self.spec.linear_num_value_heads,
            self.parallel_ctx.tp_rank,
            self.parallel_ctx.tp_size,
        )
        return self.weights.load_slice(
            name,
            slices=(
                slice(None),
                slice(start * self.spec.linear_value_head_dim, end * self.spec.linear_value_head_dim),
            ),
            device=self.parallel_ctx.device,
            dtype=self.dtype,
        ).contiguous()

    def acquire_slot(self) -> int:
        slot_id = self.kv_cache.acquire_slot()
        if self.linear_cache is not None:
            self.linear_cache.reset_slot(slot_id)
        return slot_id

    def release_slot(self, slot_id: int) -> None:
        self.kv_cache.release_slot(slot_id)
        if self.linear_cache is not None:
            self.linear_cache.reset_slot(slot_id)
        if self.kv_compressor is not None:
            self.kv_compressor.reset_slot(slot_id)

    def reset_profiler(self) -> None:
        self.profiler.reset()

    @torch.inference_mode()
    def prefill(
        self,
        *,
        slot_ids: list[int],
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        valid_lens: list[int],
        final_chunk_flags: list[bool],
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        try:
            if len(slot_ids) == 1:
                seq_len = valid_lens[0]
                slot_id = slot_ids[0]
                start_pos = self.kv_cache.slots[slot_id].seq_len
                hidden = self.embed_tokens(input_ids[0:1, :seq_len])
                for layer_idx, layer in enumerate(self.layers):
                    residual = hidden
                    hidden_norm = layer.input_layernorm(hidden)
                    if layer.attention_type == "linear_attention":
                        attn_out = self._linear_attention(
                            layer_idx=layer_idx,
                            layer=layer,
                            slot_ids=[slot_id],
                            hidden_states=hidden_norm,
                        )
                    else:
                        attn_out = self._prefill_attention(
                            layer_idx=layer_idx,
                            layer=layer,
                            hidden_states=hidden_norm,
                            slot_id=slot_id,
                            position_ids=position_ids[0:1, :seq_len],
                            start_pos=start_pos,
                            collect_kv_scores=final_chunk_flags[0],
                        )
                    hidden = residual + attn_out
                    residual = hidden
                    hidden_norm = layer.post_attention_layernorm(hidden)
                    hidden = residual + self._apply_mlp(layer, hidden_norm)

                hidden = self.final_norm(hidden)
                self.kv_cache.slots[slot_id].seq_len = start_pos + seq_len
                return self.lm_head.greedy(hidden[:, -1, :])

            hidden_rows = [
                self.embed_tokens(input_ids[row, : valid_lens[row]].unsqueeze(0))
                for row in range(len(slot_ids))
            ]
            start_positions = [self.kv_cache.slots[slot_id].seq_len for slot_id in slot_ids]
            for layer_idx, layer in enumerate(self.layers):
                next_hidden_rows = []
                for row, slot_id in enumerate(slot_ids):
                    current_hidden = hidden_rows[row]
                    query_positions = position_ids[row, : valid_lens[row]].unsqueeze(0)
                    residual = current_hidden
                    hidden_norm = layer.input_layernorm(current_hidden)
                    if layer.attention_type == "linear_attention":
                        attn_out = self._linear_attention(
                            layer_idx=layer_idx,
                            layer=layer,
                            slot_ids=[slot_id],
                            hidden_states=hidden_norm,
                        )
                    else:
                        attn_out = self._prefill_attention(
                            layer_idx=layer_idx,
                            layer=layer,
                            hidden_states=hidden_norm,
                            slot_id=slot_id,
                            position_ids=query_positions,
                            start_pos=start_positions[row],
                            collect_kv_scores=final_chunk_flags[row],
                        )
                    hidden = residual + attn_out
                    residual = hidden
                    hidden_norm = layer.post_attention_layernorm(hidden)
                    hidden = residual + self._apply_mlp(layer, hidden_norm)
                    next_hidden_rows.append(hidden)
                hidden_rows = next_hidden_rows

            last_hidden = []
            for row, hidden in enumerate(hidden_rows):
                hidden = self.final_norm(hidden)
                last_hidden.append(hidden[:, valid_lens[row] - 1, :])
            logits_input = torch.cat(last_hidden, dim=0)

            for row, slot_id in enumerate(slot_ids):
                self.kv_cache.slots[slot_id].seq_len = start_positions[row] + valid_lens[row]

            return self.lm_head.greedy(logits_input)
        finally:
            self.profiler.add("prefill_ms", (time.perf_counter() - t0) * 1000.0)

    @torch.inference_mode()
    def decode(
        self,
        *,
        slot_ids: list[int],
        input_ids: torch.Tensor,
        score_slot_ids: set[int] | None = None,
    ) -> torch.Tensor:
        t0 = time.perf_counter()
        try:
            score_slot_ids = score_slot_ids or set()
            hidden = self.embed_tokens(input_ids.view(-1, 1))
            position_ids = torch.tensor(
                [[self.kv_cache.slots[slot_id].seq_len] for slot_id in slot_ids],
                dtype=torch.long,
                device=self.parallel_ctx.device,
            )
            for layer_idx, layer in enumerate(self.layers):
                residual = hidden
                hidden_norm = layer.input_layernorm(hidden)
                if layer.attention_type == "linear_attention":
                    attn_out = self._linear_attention(
                        layer_idx=layer_idx,
                        layer=layer,
                        slot_ids=slot_ids,
                        hidden_states=hidden_norm,
                    )
                else:
                    attn_out = self._decode_attention(
                        layer_idx=layer_idx,
                        layer=layer,
                        hidden_states=hidden_norm,
                        slot_ids=slot_ids,
                        position_ids=position_ids,
                        score_slot_ids=score_slot_ids,
                    )
                hidden = residual + attn_out
                residual = hidden
                hidden_norm = layer.post_attention_layernorm(hidden)
                hidden = residual + self._apply_mlp(layer, hidden_norm)

            hidden = self.final_norm(hidden)
            next_tokens = self.lm_head.greedy(hidden[:, 0, :])
            for slot_id in slot_ids:
                self.kv_cache.slots[slot_id].seq_len += 1
            return next_tokens
        finally:
            self.profiler.add("decode_ms", (time.perf_counter() - t0) * 1000.0)

    def maybe_compress(self, slot_ids: list[int]) -> dict[int, int]:
        if self.kv_compressor is None or self.spec.num_full_attention_layers == 0:
            return {}
        new_lens: dict[int, int] = {}
        for slot_id in slot_ids:
            slot = self.kv_cache.slots[slot_id]
            if not self.kv_compressor.should_compress(slot.seq_len):
                continue
            new_lens[slot_id] = self.kv_compressor.compress_slot(
                slot_id,
                kv_cache=self.kv_cache,
                parallel_ctx=self.parallel_ctx,
            )
        return new_lens

    def _project_q_and_gate(
        self,
        layer: LayerModules,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert layer.q_proj is not None
        q_raw = layer.q_proj(hidden_states)
        gate = None
        if self.spec.q_proj_has_gate:
            bsz, seq_len, _ = q_raw.shape
            q_packed = q_raw.view(bsz, seq_len, self.spec.local_num_heads, self.spec.head_dim * 2)
            q_states, gate_states = torch.chunk(q_packed, 2, dim=-1)
            q = q_states.transpose(1, 2).contiguous()
            gate = gate_states.reshape(bsz, seq_len, -1).contiguous()
            return q, gate
        q = self._shape_q(q_raw)
        return q, gate

    def _prefill_attention(
        self,
        *,
        layer_idx: int,
        layer: LayerModules,
        hidden_states: torch.Tensor,
        slot_id: int,
        position_ids: torch.Tensor,
        start_pos: int,
        collect_kv_scores: bool,
    ) -> torch.Tensor:
        kv_layer_idx = self.spec.kv_layer_map[layer_idx]
        if kv_layer_idx is None:
            raise RuntimeError("linear_attention 层不能走 paged KV prefill")

        q, gate = self._project_q_and_gate(layer, hidden_states)
        assert layer.k_proj is not None and layer.v_proj is not None
        k = self._shape_kv(layer.k_proj(hidden_states))
        v = self._shape_kv(layer.v_proj(hidden_states))
        if layer.q_norm is not None:
            q = layer.q_norm(q)
            k = layer.k_norm(k)
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        total_len = start_pos + hidden_states.shape[1]
        self.kv_cache.ensure_blocks_for(slot_id, total_len)
        self.kv_cache.write_prefill_tokens(
            kv_layer_idx,
            slot_id,
            k[0].transpose(0, 1).contiguous(),
            v[0].transpose(0, 1).contiguous(),
            start_pos=start_pos,
        )

        max_window = layer.sliding_window
        k_all, v_all, key_start = self.kv_cache.gather_kv(
            kv_layer_idx,
            slot_id,
            max_window=max_window,
            seq_len=total_len,
        )
        k_all = k_all.unsqueeze(0)
        v_all = v_all.unsqueeze(0)
        k_rep = self._expand_kv_for_local_heads(k_all)
        v_rep = self._expand_kv_for_local_heads(v_all)
        attn_bias = self._build_causal_mask(
            query_positions=position_ids[0],
            kv_len=k_rep.shape[-2],
            key_start=key_start,
            window_size=max_window,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        out = F.scaled_dot_product_attention(
            q,
            k_rep,
            v_rep,
            attn_mask=attn_bias,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(1, hidden_states.shape[1], -1)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        if collect_kv_scores and self.kv_compressor is not None and layer.sliding_window is None:
            self._accumulate_prefill_scores(
                slot_id=slot_id,
                q=q,
                k=k_rep,
                query_positions=position_ids[0],
            )
        assert layer.o_proj is not None
        return layer.o_proj(out)

    def _decode_attention(
        self,
        *,
        layer_idx: int,
        layer: LayerModules,
        hidden_states: torch.Tensor,
        slot_ids: list[int],
        position_ids: torch.Tensor,
        score_slot_ids: set[int],
    ) -> torch.Tensor:
        kv_layer_idx = self.spec.kv_layer_map[layer_idx]
        if kv_layer_idx is None:
            raise RuntimeError("linear_attention 层不能走 paged KV decode")

        for slot_id in slot_ids:
            self.kv_cache.ensure_blocks_for(slot_id, self.kv_cache.slots[slot_id].seq_len + 1)

        q, gate = self._project_q_and_gate(layer, hidden_states)
        assert layer.k_proj is not None and layer.v_proj is not None
        k = self._shape_kv(layer.k_proj(hidden_states))
        v = self._shape_kv(layer.v_proj(hidden_states))
        if layer.q_norm is not None:
            q = layer.q_norm(q)
            k = layer.k_norm(k)
        cos, sin = self.rotary_emb(q, position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        meta = self.kv_cache.build_decode_metadata(slot_ids)
        self.kv_cache.write_decode_batch(
            layer_idx=kv_layer_idx,
            k=k.squeeze(2),
            v=v.squeeze(2),
            phys_blocks=meta.phys_blocks,
            slot_offsets=meta.slot_offsets,
        )
        local_out = paged_attn_decode(
            q.squeeze(2),
            self.kv_cache.data[kv_layer_idx],
            meta.block_table,
            meta.seq_lens,
            sliding_window=layer.sliding_window,
            q_to_kv=self.local_q_to_kv,
        )
        if score_slot_ids and self.kv_compressor is not None and layer.sliding_window is None:
            for row, slot_id in enumerate(slot_ids):
                if slot_id in score_slot_ids:
                    self._accumulate_decode_score(
                        kv_layer_idx=kv_layer_idx,
                        slot_id=slot_id,
                        q=q[row : row + 1],
                    )
        out = local_out.reshape(hidden_states.shape[0], 1, -1)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        assert layer.o_proj is not None
        return layer.o_proj(out)

    def _linear_attention(
        self,
        *,
        layer_idx: int,
        layer: LayerModules,
        slot_ids: list[int],
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.linear_cache is None or layer.linear_attn is None:
            raise RuntimeError("当前层未初始化 linear attention cache")
        prev_conv = self._stack_linear_conv_states(slot_ids, layer_idx, layer.linear_attn)
        prev_recurrent = self._stack_linear_recurrent_states(slot_ids, layer_idx, layer.linear_attn)
        out, next_conv, next_recurrent = layer.linear_attn(
            hidden_states,
            prev_conv_state=prev_conv,
            prev_recurrent_state=prev_recurrent,
        )
        if next_conv is not None:
            for row, slot_id in enumerate(slot_ids):
                self.linear_cache.conv_states[slot_id][layer_idx] = next_conv[row].contiguous()
        if next_recurrent is not None:
            for row, slot_id in enumerate(slot_ids):
                self.linear_cache.recurrent_states[slot_id][layer_idx] = next_recurrent[row].contiguous()
        return out

    def _stack_linear_conv_states(
        self,
        slot_ids: list[int],
        layer_idx: int,
        layer: ParallelGatedDeltaNet,
    ) -> torch.Tensor | None:
        if layer.conv_state_len == 0:
            return None
        states = []
        for slot_id in slot_ids:
            state = self.linear_cache.conv_states[slot_id][layer_idx]
            if state is None:
                state = torch.zeros(
                    layer.conv_dim,
                    layer.conv_state_len,
                    dtype=self.dtype,
                    device=self.parallel_ctx.device,
                )
            states.append(state)
        return torch.stack(states, dim=0)

    def _stack_linear_recurrent_states(
        self,
        slot_ids: list[int],
        layer_idx: int,
        layer: ParallelGatedDeltaNet,
    ) -> torch.Tensor:
        states = []
        for slot_id in slot_ids:
            state = self.linear_cache.recurrent_states[slot_id][layer_idx]
            if state is None:
                state = torch.zeros(
                    layer.num_v_heads,
                    layer.head_k_dim,
                    layer.head_v_dim,
                    dtype=torch.float32,
                    device=self.parallel_ctx.device,
                )
            states.append(state)
        return torch.stack(states, dim=0)

    def _accumulate_prefill_scores(
        self,
        *,
        slot_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        query_positions: torch.Tensor,
    ) -> None:
        recent = min(self.app_config.kv_cache.compression.recent_size, q.shape[2])
        q_tail = q[:, :, -recent:, :].float()
        scores = torch.matmul(q_tail, k.transpose(-1, -2).float()) / math.sqrt(self.spec.head_dim)
        key_len = k.shape[-2]
        key_positions = torch.arange(key_len, device=q.device)
        query_tail_positions = query_positions[-recent:]
        future_mask = key_positions.view(1, 1, 1, key_len) > query_tail_positions.view(1, 1, recent, 1)
        scores = scores.masked_fill(future_mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1).mean(dim=(0, 1, 2))
        self.kv_compressor.accumulate(slot_id, probs)

    def _accumulate_decode_score(
        self,
        *,
        kv_layer_idx: int,
        slot_id: int,
        q: torch.Tensor,
    ) -> None:
        k_all, _, _ = self.kv_cache.gather_kv(
            kv_layer_idx,
            slot_id,
            seq_len=self.kv_cache.slots[slot_id].seq_len + 1,
        )
        if k_all.shape[1] == 0:
            return
        k_rep = self._expand_kv_for_local_heads(k_all.unsqueeze(0))
        scores = torch.matmul(q.float(), k_rep.transpose(-1, -2).float()) / math.sqrt(self.spec.head_dim)
        probs = torch.softmax(scores[:, :, 0, :], dim=-1).mean(dim=(0, 1))
        self.kv_compressor.accumulate(slot_id, probs)

    def _apply_mlp(self, layer: LayerModules, hidden_states: torch.Tensor) -> torch.Tensor:
        if isinstance(layer.mlp, ParallelSparseMoeBlock):
            return layer.mlp(hidden_states, profiler=self.profiler)
        return layer.mlp(hidden_states)

    def _expand_kv_for_local_heads(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[1] == self.spec.local_num_heads:
            return hidden_states
        return hidden_states.index_select(1, self.local_q_to_kv)

    def _build_causal_mask(
        self,
        *,
        query_positions: torch.Tensor,
        kv_len: int,
        key_start: int,
        window_size: int | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key_positions = torch.arange(key_start, key_start + kv_len, device=device)
        allowed = key_positions.view(1, 1, 1, kv_len) <= query_positions.view(1, 1, -1, 1)
        if window_size is not None:
            lower = query_positions.view(1, 1, -1, 1) - window_size + 1
            allowed = allowed & (key_positions.view(1, 1, 1, kv_len) >= lower)
        mask = torch.zeros((1, 1, query_positions.shape[0], kv_len), dtype=dtype, device=device)
        mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
        return mask

    def _shape_q(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.spec.local_num_heads, self.spec.head_dim).transpose(1, 2).contiguous()

    def _shape_kv(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.spec.local_num_kv_heads, self.spec.head_dim).transpose(1, 2).contiguous()


def load_runtime_config(model_path: str):
    try:
        cfg = AutoConfig.from_pretrained(
            model_path,
            trust_remote_code=True,
        )
    except Exception:
        cfg = _load_config_from_json(model_path)
    cfg = _normalize_runtime_config(cfg)
    _validate_supported_architecture(cfg, model_path)
    return cfg


def _namespace_from_mapping(value: Any):
    if isinstance(value, Mapping):
        return SimpleNamespace(**{key: _namespace_from_mapping(inner) for key, inner in value.items()})
    if isinstance(value, list):
        return [_namespace_from_mapping(item) for item in value]
    return value


def _load_config_from_json(model_path: str):
    config_path = Path(model_path).expanduser().resolve() / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到 config.json: {config_path}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return _namespace_from_mapping(payload)


def _normalize_runtime_config(cfg):
    checkpoint_model_type = getattr(cfg, "model_type", "<unknown>")
    if checkpoint_model_type == "qwen3_5_moe":
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is None:
            raise UnsupportedModelArchitectureError("qwen3_5_moe checkpoint 缺少 text_config，无法构建文本推理 runtime")
        if isinstance(text_cfg, dict):
            text_cfg = _namespace_from_mapping(text_cfg)
        text_cfg.checkpoint_model_type = checkpoint_model_type
        if not hasattr(text_cfg, "model_type"):
            text_cfg.model_type = "qwen3_5_moe_text"
        text_cfg = _normalize_text_rope_fields(text_cfg)
        if getattr(text_cfg, "layer_types", None) is None:
            interval_pattern = int(getattr(text_cfg, "full_attention_interval", 4))
            text_cfg.layer_types = [
                "linear_attention" if bool((idx + 1) % interval_pattern) else "full_attention"
                for idx in range(text_cfg.num_hidden_layers)
            ]
        return text_cfg
    cfg.checkpoint_model_type = checkpoint_model_type
    if checkpoint_model_type.startswith("qwen3"):
        cfg = _normalize_text_rope_fields(cfg)
    return cfg


def _normalize_text_rope_fields(cfg):
    rope_parameters = getattr(cfg, "rope_parameters", None)
    if rope_parameters is None:
        return cfg
    if isinstance(rope_parameters, SimpleNamespace):
        rope_parameters = vars(rope_parameters)
    cfg.rope_parameters = rope_parameters
    if not hasattr(cfg, "rope_theta"):
        cfg.rope_theta = rope_parameters.get("rope_theta", 10000.0)
    if not hasattr(cfg, "partial_rotary_factor"):
        cfg.partial_rotary_factor = rope_parameters.get("partial_rotary_factor", 1.0)
    rope_scaling = dict(rope_parameters)
    rope_scaling.setdefault("rope_type", rope_scaling.get("type", "default"))
    rope_scaling.pop("rope_theta", None)
    cfg.rope_scaling = rope_scaling if rope_scaling else None
    return cfg


def _validate_supported_architecture(cfg, model_path: str) -> None:
    model_type = getattr(cfg, "model_type", "<unknown>")
    if model_type.startswith("qwen3_5_moe"):
        layer_types = list(getattr(cfg, "layer_types", []))
        unsupported = [layer_type for layer_type in layer_types if layer_type not in {"full_attention", "linear_attention"}]
        if unsupported:
            raise UnsupportedModelArchitectureError(
                f"qwen3_5_moe checkpoint 包含当前 runtime 未支持的 layer_types={sorted(set(unsupported))}。模型路径: {model_path}"
            )
        return
    if not (model_type.startswith("qwen2") or model_type.startswith("qwen3")):
        raise UnsupportedModelArchitectureError(
            "当前 H100-4 runtime 仅支持 Qwen-family checkpoint，"
            f"但检测到 model_type={model_type}。模型路径: {model_path}"
        )
