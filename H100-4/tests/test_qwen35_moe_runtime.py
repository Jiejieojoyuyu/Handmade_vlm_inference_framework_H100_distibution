from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.config import AppConfig, DistributedConfig, KVCacheConfig, ModelConfig, SchedulerConfig
from h1004.distributed import ParallelContext
from h1004.rope import RotaryEmbedding
from h1004.runtime import ParallelExperts, QwenRuntime


TOKENIZER_SOURCE = Path("/home/jiejieojoyuyu/chuangzhi_project/model")


class Qwen35MoeRuntimeTest(unittest.TestCase):
    def test_parallel_experts_only_execute_local_expert_range(self) -> None:
        ctx = ParallelContext(rank=0, local_rank=0, world_size=1)
        experts = ParallelExperts(
            gate_up_proj=torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32),
            down_proj=torch.tensor([[[1.0], [2.0]]], dtype=torch.float32),
            expert_start=1,
            parallel_ctx=ctx,
            act_fn=lambda x: x,
        )
        hidden = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32)
        top_k_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        top_k_weights = torch.ones_like(top_k_index, dtype=torch.float32)
        output = experts(hidden, top_k_index, top_k_weights)
        expected = torch.tensor([[6.0, 12.0], [20.0, 40.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(output, expected))

    def test_q_proj_gate_split_is_per_head(self) -> None:
        runtime = QwenRuntime.__new__(QwenRuntime)
        runtime.spec = SimpleNamespace(q_proj_has_gate=True, local_num_heads=2, head_dim=4)
        packed = torch.tensor(
            [[[0, 1, 2, 3, 100, 101, 102, 103, 10, 11, 12, 13, 110, 111, 112, 113]]],
            dtype=torch.float32,
        )
        layer = SimpleNamespace(q_proj=lambda _: packed)
        q, gate = QwenRuntime._project_q_and_gate(runtime, layer, torch.empty(1, 1, 1))
        self.assertTrue(torch.equal(q[0, 0, 0], torch.tensor([0, 1, 2, 3], dtype=torch.float32)))
        self.assertTrue(torch.equal(q[0, 1, 0], torch.tensor([10, 11, 12, 13], dtype=torch.float32)))
        self.assertTrue(
            torch.equal(
                gate[0, 0],
                torch.tensor([100, 101, 102, 103, 110, 111, 112, 113], dtype=torch.float32),
            )
        )

    def test_qwen35_text_rope_matches_interleaved_mrope_layout(self) -> None:
        config = SimpleNamespace(
            model_type="qwen3_5_moe_text",
            max_position_embeddings=128,
            head_dim=24,
            hidden_size=96,
            num_attention_heads=4,
            rope_theta=10000.0,
            partial_rotary_factor=0.25,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 1]},
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 1],
            },
        )
        rotary = RotaryEmbedding(config)
        x = torch.zeros(1, 2, 1, 24, dtype=torch.float32)
        position_ids = torch.tensor([[0, 1]], dtype=torch.long)
        cos, sin = rotary(x, position_ids)

        inv_freq = rotary.inv_freq.float()
        pos = position_ids[None, ...].expand(3, position_ids.shape[0], -1).float()
        inv_freq_expanded = inv_freq[None, None, :, None].expand(3, position_ids.shape[0], -1, 1)
        freqs = (inv_freq_expanded @ pos[:, :, None, :]).transpose(2, 3)
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        expected_cos = emb.cos().to(dtype=x.dtype)
        expected_sin = emb.sin().to(dtype=x.dtype)
        self.assertTrue(torch.allclose(cos, expected_cos))
        self.assertTrue(torch.allclose(sin, expected_sin))

    def test_synthetic_qwen35_moe_prefill_decode(self) -> None:
        if not TOKENIZER_SOURCE.exists():
            self.skipTest(f"tokenizer source not found: {TOKENIZER_SOURCE}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            AutoTokenizer.from_pretrained(TOKENIZER_SOURCE, trust_remote_code=True).save_pretrained(tmp_path)
            self._write_config(tmp_path)
            self._write_weights(tmp_path)

            cfg = AppConfig(
                model=ModelConfig(path=str(tmp_path), dtype="float32"),
                distributed=DistributedConfig(tp_size=1),
                kv_cache=KVCacheConfig(block_size=4, num_blocks=32),
                scheduler=SchedulerConfig(max_batch_size=2, prefill_chunk_size=8),
            )
            parallel_ctx = ParallelContext(
                rank=0,
                local_rank=0,
                world_size=1,
                device=torch.device("cpu"),
                backend="gloo",
            )
            runtime = QwenRuntime(cfg, parallel_ctx)
            slot_id = runtime.acquire_slot()
            try:
                input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
                position_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
                next_token = runtime.prefill(
                    slot_ids=[slot_id],
                    input_ids=input_ids,
                    position_ids=position_ids,
                    valid_lens=[3],
                    final_chunk_flags=[True],
                )
                self.assertEqual(tuple(next_token.shape), (1,))
                decode_token = runtime.decode(
                    slot_ids=[slot_id],
                    input_ids=next_token,
                )
                self.assertEqual(tuple(decode_token.shape), (1,))
            finally:
                runtime.release_slot(slot_id)

    def _write_config(self, model_dir: Path) -> None:
        payload = {
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "vocab_size": 128,
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "hidden_act": "silu",
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "attention_bias": False,
                "head_dim": 8,
                "moe_intermediate_size": 16,
                "shared_expert_intermediate_size": 8,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "layer_types": ["full_attention", "linear_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                },
                "tie_word_embeddings": False,
            },
            "vision_config": {},
            "tie_word_embeddings": False,
        }
        (model_dir / "config.json").write_text(json.dumps(payload), encoding="utf-8")

    def _write_weights(self, model_dir: Path) -> None:
        torch.manual_seed(0)
        tensors: dict[str, torch.Tensor] = {}
        hidden = 32
        vocab = 128
        moe_inter = 16
        shared_inter = 8
        num_experts = 4
        head_dim = 8
        num_heads = 4
        num_kv_heads = 1
        linear_k_heads = 2
        linear_v_heads = 4
        linear_k_dim = 4
        linear_v_dim = 4
        linear_value_dim = linear_v_heads * linear_v_dim
        linear_conv_dim = linear_k_heads * linear_k_dim * 2 + linear_value_dim

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(*shape, dtype=torch.float32) * 0.02

        base = "model.language_model"
        tensors[f"{base}.embed_tokens.weight"] = randn(vocab, hidden)
        tensors[f"{base}.norm.weight"] = randn(hidden)
        tensors["lm_head.weight"] = randn(vocab, hidden)

        for layer_idx, layer_type in enumerate(["full_attention", "linear_attention"]):
            prefix = f"{base}.layers.{layer_idx}"
            tensors[f"{prefix}.input_layernorm.weight"] = randn(hidden)
            tensors[f"{prefix}.post_attention_layernorm.weight"] = randn(hidden)
            tensors[f"{prefix}.mlp.gate.weight"] = randn(num_experts, hidden)
            tensors[f"{prefix}.mlp.experts.gate_up_proj"] = randn(num_experts, 2 * moe_inter, hidden)
            tensors[f"{prefix}.mlp.experts.down_proj"] = randn(num_experts, hidden, moe_inter)
            tensors[f"{prefix}.mlp.shared_expert.gate_proj.weight"] = randn(shared_inter, hidden)
            tensors[f"{prefix}.mlp.shared_expert.up_proj.weight"] = randn(shared_inter, hidden)
            tensors[f"{prefix}.mlp.shared_expert.down_proj.weight"] = randn(hidden, shared_inter)
            tensors[f"{prefix}.mlp.shared_expert_gate.weight"] = randn(1, hidden)
            if layer_type == "full_attention":
                tensors[f"{prefix}.self_attn.q_proj.weight"] = randn(num_heads * head_dim * 2, hidden)
                tensors[f"{prefix}.self_attn.k_proj.weight"] = randn(num_kv_heads * head_dim, hidden)
                tensors[f"{prefix}.self_attn.v_proj.weight"] = randn(num_kv_heads * head_dim, hidden)
                tensors[f"{prefix}.self_attn.o_proj.weight"] = randn(hidden, num_heads * head_dim)
                tensors[f"{prefix}.self_attn.q_norm.weight"] = randn(head_dim)
                tensors[f"{prefix}.self_attn.k_norm.weight"] = randn(head_dim)
            else:
                lp = f"{prefix}.linear_attn"
                tensors[f"{lp}.in_proj_qkv.weight"] = randn(linear_conv_dim, hidden)
                tensors[f"{lp}.in_proj_z.weight"] = randn(linear_value_dim, hidden)
                tensors[f"{lp}.in_proj_b.weight"] = randn(linear_v_heads, hidden)
                tensors[f"{lp}.in_proj_a.weight"] = randn(linear_v_heads, hidden)
                tensors[f"{lp}.conv1d.weight"] = randn(linear_conv_dim, 1, 4)
                tensors[f"{lp}.dt_bias"] = randn(linear_v_heads)
                tensors[f"{lp}.A_log"] = randn(linear_v_heads)
                tensors[f"{lp}.norm.weight"] = torch.ones(linear_v_dim, dtype=torch.float32)
                tensors[f"{lp}.out_proj.weight"] = randn(hidden, linear_value_dim)

        save_file(tensors, str(model_dir / "model.safetensors"))


if __name__ == "__main__":
    unittest.main()
