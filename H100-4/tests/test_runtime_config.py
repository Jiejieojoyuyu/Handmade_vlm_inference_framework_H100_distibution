from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h1004.runtime import RuntimeSpec, load_runtime_config


class RuntimeConfigTest(unittest.TestCase):
    def test_kv_heads_smaller_than_tp_size_is_supported(self) -> None:
        cfg = SimpleNamespace(
            model_type="qwen3_5_moe_text",
            checkpoint_model_type="qwen3_5_moe",
            vocab_size=151936,
            hidden_size=4096,
            moe_intermediate_size=1024,
            shared_expert_intermediate_size=512,
            num_experts=16,
            num_experts_per_tok=4,
            num_hidden_layers=4,
            num_attention_heads=64,
            num_key_value_heads=2,
            head_dim=128,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=False,
            attention_bias=False,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        )
        spec = RuntimeSpec.from_hf_config(cfg, tp_size=4, tp_rank=2)
        self.assertEqual(spec.local_num_heads, 16)
        self.assertEqual(spec.local_num_kv_heads, 1)
        self.assertEqual(spec.kv_head_start, 1)
        self.assertEqual(spec.kv_head_end, 2)
        self.assertEqual(spec.local_q_to_kv, [0] * 16)

    def test_normalizes_qwen35_moe_text_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "vocab_size": 151936,
                    "hidden_size": 4096,
                    "moe_intermediate_size": 1024,
                    "shared_expert_intermediate_size": 512,
                    "num_experts": 16,
                    "num_experts_per_tok": 4,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "linear_num_key_heads": 8,
                    "linear_num_value_heads": 16,
                    "linear_key_head_dim": 64,
                    "linear_value_head_dim": 64,
                    "linear_conv_kernel_dim": 4,
                    "rms_norm_eps": 1e-6,
                    "hidden_act": "silu",
                    "max_position_embeddings": 32768,
                    "full_attention_interval": 2,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 1000000.0,
                        "partial_rotary_factor": 0.25,
                    },
                },
            }
            Path(tmpdir, "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            runtime_cfg = load_runtime_config(tmpdir)
            self.assertEqual(runtime_cfg.model_type, "qwen3_5_moe_text")
            self.assertEqual(runtime_cfg.checkpoint_model_type, "qwen3_5_moe")
            self.assertEqual(runtime_cfg.layer_types, ["linear_attention", "full_attention", "linear_attention", "full_attention"])
            self.assertEqual(runtime_cfg.rope_theta, 1000000.0)
            self.assertEqual(runtime_cfg.partial_rotary_factor, 0.25)

    def test_experts_are_sharded_by_ep_rank(self) -> None:
        cfg = SimpleNamespace(
            model_type="qwen3_5_moe_text",
            checkpoint_model_type="qwen3_5_moe",
            vocab_size=32000,
            hidden_size=1024,
            moe_intermediate_size=512,
            shared_expert_intermediate_size=256,
            num_experts=16,
            num_experts_per_tok=4,
            num_hidden_layers=2,
            num_attention_heads=16,
            num_key_value_heads=4,
            head_dim=64,
            linear_num_key_heads=0,
            linear_num_value_heads=0,
            linear_key_head_dim=0,
            linear_value_head_dim=0,
            linear_conv_kernel_dim=0,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=False,
            attention_bias=False,
            layer_types=["full_attention", "full_attention"],
        )
        spec = RuntimeSpec.from_hf_config(cfg, tp_size=2, tp_rank=1, ep_size=2, ep_rank=1)
        self.assertEqual(spec.expert_start, 8)
        self.assertEqual(spec.expert_end, 16)
        self.assertEqual(spec.local_num_experts, 8)


if __name__ == "__main__":
    unittest.main()
