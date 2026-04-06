from __future__ import annotations

import torch
from torch import nn

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_out = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_out = (k_rot * cos) + (rotate_half(k_rot) * sin)
    if q_pass.shape[-1] > 0:
        q_out = torch.cat([q_out, q_pass], dim=-1)
    if k_pass.shape[-1] > 0:
        k_out = torch.cat([k_out, k_pass], dim=-1)
    return q_out, k_out


class RotaryEmbedding(nn.Module):
    def __init__(self, config, device: torch.device | None = None):
        super().__init__()
        self.config = config
        rope_parameters = getattr(config, "rope_parameters", None)
        if rope_parameters is not None and not isinstance(rope_parameters, dict):
            rope_parameters = vars(rope_parameters)
        self.rope_parameters = rope_parameters
        self.rope_type = (
            config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
            if getattr(config, "rope_scaling", None)
            else (rope_parameters.get("rope_type", "default") if rope_parameters else "default")
        )
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, attention_scaling = self.rope_init_fn(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
        self.attention_scaling = attention_scaling
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.mrope_section = (rope_parameters or {}).get("mrope_section", [11, 11, 10])

    def _apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = int(self.mrope_section[dim]) * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    def _maybe_update(self, position_ids: torch.Tensor, device: torch.device) -> None:
        seq_len = int(position_ids.max().item()) + 1 if position_ids.numel() else 0
        if "dynamic" in self.rope_type and seq_len > self.max_seq_len_cached:
            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=seq_len)
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.max_seq_len_cached = seq_len
        elif self.rope_type == "longrope":
            original = getattr(self.config, "original_max_position_embeddings", self.original_max_seq_len)
            if seq_len > original:
                inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=original + 1)
                self.register_buffer("inv_freq", inv_freq, persistent=False)
            else:
                self.register_buffer("inv_freq", self.original_inv_freq.to(device), persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._maybe_update(position_ids, x.device)
        inv_freq = self.inv_freq.to(device=x.device)
        if getattr(self.config, "model_type", "").startswith("qwen3_5_moe"):
            if position_ids.ndim == 2:
                position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
            position_ids = position_ids.to(device=x.device, dtype=torch.float32)
            inv_freq_expanded = inv_freq[None, None, :, None].float().expand(
                position_ids.shape[0],
                position_ids.shape[1],
                -1,
                1,
            )
            position_ids_expanded = position_ids[:, :, None, :].float()
            freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2, 3)
            freqs = self._apply_interleaved_mrope(freqs)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos().to(dtype=x.dtype) * self.attention_scaling
            sin = emb.sin().to(dtype=x.dtype) * self.attention_scaling
            return cos, sin
        position_ids = position_ids.to(device=x.device, dtype=torch.float32)
        freqs = torch.einsum("bs,d->bsd", position_ids, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=x.dtype) * self.attention_scaling
        sin = emb.sin().to(dtype=x.dtype) * self.attention_scaling
        return cos, sin
