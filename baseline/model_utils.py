#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型加载与 KV cache 上下文构建：
  load_model()          —— 加载 tokenizer 与模型
  build_paged_context() —— 构建 PagedAttentionContext
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from backend_router import ModelRoute, detect_model_route
from config import DEVICE, DTYPE, BLOCK_SIZE, NUM_BLOCKS
from config import KV_COMPRESS_ENABLE, KV_MAX_LEN, KV_BUDGET, KV_SINK_SIZE, KV_RECENT_SIZE
from kv_cache import BlockAllocator, KVCachePool
from attention import PagedAttentionContext, _resolve_rope_fn, _get_transformer_layers
from kv_compress import KVCompressor
from triton_kernel import swiglu_fused_gemv, fused_rms_norm


def load_model(model_path: str, quantization: str = None):
    """
    quantization 可选值：
      None / "fp16"  —— 默认 float16（原始行为）
      "int8"         —— BitsAndBytes 8-bit 量化
      "int4"         —— BitsAndBytes 4-bit NF4 量化
      "gptq"         —— 直接从 safetensors 加载预量化 GPTQ 模型（不依赖 auto-gptq）
      "awq"          —— 预量化 AWQ 模型（需安装 autoawq）
    """
    print(f"[INFO] 加载模型: {model_path}  量化方式: {quantization or 'fp16'}")
    route = detect_model_route(model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        route.loader_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quantization == "gptq":
        # 直接解析 safetensors，反量化 GPTQ int8 权重为 fp16，无需 auto-gptq。
        model = _load_gptq_safetensors_model(route.loader_path)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters()) / 1e9
        mem_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"[INFO] 加载完成 | 参数量: {n_params:.2f}B | 显存: {mem_gb:.2f} GB")
        return tokenizer, model

    load_kwargs = dict(
        device_map={"": DEVICE},
        trust_remote_code=True,
    )

    if quantization == "int8":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "int4":
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=DTYPE,
            bnb_4bit_use_double_quant=True,
        )
    else:
        # fp16 / awq：直接以 DTYPE 加载；
        # AWQ 模型的 quantization_config 已内嵌在 config.json 中，
        # transformers 会自动读取，无需额外指定。
        load_kwargs["torch_dtype"] = DTYPE

    if route.model_format == "hf_dir":
        model = AutoModelForCausalLM.from_pretrained(route.loader_path, **load_kwargs)
    else:
        model = _load_model_from_checkpoint(route)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    mem_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[INFO] 加载完成 | 参数量: {n_params:.2f}B | 显存: {mem_gb:.2f} GB")
    return tokenizer, model


def _read_quant_cfg(model_path: Path) -> dict:
    """从 quantize_config.json 或 config.json 中读取 GPTQ 量化参数。"""
    qcfg_file = model_path / "quantize_config.json"
    if qcfg_file.exists():
        with open(qcfg_file) as f:
            return json.load(f)
    cfg_file = model_path / "config.json"
    if cfg_file.exists():
        with open(cfg_file) as f:
            return json.load(f).get("quantization_config", {})
    return {}


def _get_shard_files(model_path: Path) -> list[Path]:
    """按 index.json 顺序（或文件名排序）返回所有 safetensors shard 路径。"""
    index_file = model_path / "model.safetensors.index.json"
    if index_file.exists():
        with open(index_file) as f:
            index = json.load(f)
        seen: set[str] = set()
        files: list[Path] = []
        for fname in index.get("weight_map", {}).values():
            if fname not in seen:
                seen.add(fname)
                files.append(model_path / fname)
        return files
    return sorted(model_path.glob("*.safetensors"))


def _collect_layer_tensors(shard_files: list[Path]):
    """
    遍历所有 shard，将张量按 GPTQ 层前缀分组：
      layer_tensors : {prefix: {suffix: tensor}}   (qweight / scales / qzeros / g_idx / bias)
      passthrough   : {key: tensor}                (其余非量化权重)
    """
    _QUANT_SUFFIXES = (".qweight", ".scales", ".qzeros", ".g_idx", ".bias")

    layer_tensors: dict[str, dict[str, torch.Tensor]] = {}
    passthrough:   dict[str, torch.Tensor]             = {}

    def _register(key: str, tensor: torch.Tensor) -> None:
        for suffix in _QUANT_SUFFIXES:
            if key.endswith(suffix):
                prefix = key[: -len(suffix)]
                layer_tensors.setdefault(prefix, {})[suffix[1:]] = tensor
                return
        passthrough[key] = tensor

    for shard in shard_files:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                _register(key, f.get_tensor(key))

    return layer_tensors, passthrough


def _set_submodule(
    model: torch.nn.Module, name: str, new_module: torch.nn.Module
) -> None:
    """按点分路径找到父模块并替换子模块。"""
    parts  = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


# ─────────────────────────────────────────────────────────────────────────────
# GPTQ int4：保留量化格式，用 QuantLinear4bit + Triton kernel 做推理
# ─────────────────────────────────────────────────────────────────────────────

def _load_gptq_int4_model(model_dir: str, quant_cfg: dict):
    """
    加载 GPTQ int4 / int8 模型，权重保持 packed intN 格式。
    用 QuantLinearGPTQ 替换 nn.Linear，forward 时由 Triton WNA16 kernel 在线解包。

    流程：
      1. 用标准架构实例化模型（删 quantization_config 防 transformers 干预）。
      2. 读取所有 safetensors shard。
      3. passthrough 键直接 load_state_dict。
      4. 量化层（含 qweight）→ 创建 QuantLinearGPTQ 并替换。
    """
    import torch.nn as nn
    from quant_linear import QuantLinearGPTQ

    model_path = Path(model_dir)
    bits       = int(quant_cfg.get("bits", 4))
    group_size = int(quant_cfg.get("group_size", 128))
    sym        = bool(quant_cfg.get("sym", False))

    # ── 1. 实例化标准架构 ────────────────────────────────────────────────────
    config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    model = model.to(dtype=DTYPE)

    # ── 2 & 3. 加载 shard，分拣量化 / passthrough 键 ────────────────────────
    shard_files = _get_shard_files(model_path)
    if not shard_files:
        raise FileNotFoundError(f"在 {model_path} 下未找到 .safetensors 文件")
    print(f"[INFO] 共 {len(shard_files)} 个 safetensors shard")

    layer_tensors, passthrough = _collect_layer_tensors(shard_files)

    # passthrough（embed / norm / lm_head 等非量化层）直接加载
    _, unexpected = model.load_state_dict(passthrough, strict=False)
    if unexpected:
        print(f"[WARN] passthrough 多余键（前8）: {unexpected[:8]}")

    # ── 4. 替换量化层为 QuantLinear4bit ─────────────────────────────────────
    module_map = dict(model.named_modules())
    replaced   = 0

    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if name not in layer_tensors:
            continue
        tensors = layer_tensors[name]
        if "qweight" not in tensors or "scales" not in tensors:
            continue

        qweight = tensors["qweight"]
        scales  = tensors["scales"].to(DTYPE)
        qzeros  = tensors.get("qzeros")
        g_idx   = tensors.get("g_idx")
        bias_t  = tensors.get("bias")

        pack_factor  = 32 // bits
        in_features  = qweight.shape[0] * pack_factor
        out_features = qweight.shape[1]

        # trivial g_idx（g_idx[k] = k // group_size）不含 act-order 信息，
        # 直接丢弃，走高效 Triton 路径；否则保留走 CPU fallback。
        if g_idx is not None:
            expected = torch.arange(in_features, dtype=g_idx.dtype) // group_size
            if torch.equal(g_idx.cpu(), expected):
                g_idx = None

        quant_lin = QuantLinearGPTQ(
            in_features, out_features,
            bias_t.to(DTYPE) if bias_t is not None else None,
            qweight, scales, qzeros, g_idx,
            group_size, sym, bits,
        )
        _set_submodule(model, name, quant_lin)
        replaced += 1

    print(f"[INFO] 已替换 {replaced} 个 nn.Linear → QuantLinearGPTQ (int{bits})")

    if hasattr(model, "tie_weights"):
        model.tie_weights()

    model.to(device=DEVICE)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# GPTQ int8（或通用位宽）：加载时反量化为 fp16，走标准推理路径
# ─────────────────────────────────────────────────────────────────────────────

def _load_gptq_safetensors_model(model_dir: str):
    """
    直接从 safetensors 文件加载 GPTQ 预量化模型，不依赖 auto-gptq。
    bits=4 时自动分流到 _load_gptq_int4_model（保留量化格式 + Triton kernel）。
    bits=8 时在加载时反量化为 fp16，走标准推理路径。
    """
    model_path = Path(model_dir)
    quant_cfg  = _read_quant_cfg(model_path)

    bits:       int  = int(quant_cfg.get("bits", 8))
    group_size: int  = int(quant_cfg.get("group_size", 128))
    sym:        bool = bool(quant_cfg.get("sym", True))
    print(f"[INFO] GPTQ 量化参数: bits={bits}  group_size={group_size}  sym={sym}")

    # bits=4 或 bits=8：保留量化格式，走 WNA16 kernel 路径
    if bits in (4, 8):
        return _load_gptq_int4_model(model_dir, quant_cfg)

    raise ValueError(
        f"_load_gptq_safetensors_model 仅支持 bits=4/8，当前 bits={bits}"
    )


def _dequantize_gptq_layer(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    g_idx: torch.Tensor | None,
    bits: int,
    group_size: int,
    sym: bool,
) -> torch.Tensor:
    """
    将单个 GPTQ 量化线性层的权重反量化为 float32，再由调用方转 DTYPE。

    auto-gptq / GPTQ 格式约定
    ──────────────────────────
    qweight : [in_features // pack_factor, out_features]  int32
              pack_factor = 32 // bits（每个 int32 沿行方向打包 pack_factor 个值）
    scales  : [num_groups, out_features]                  float16
    qzeros  : [num_groups, out_features // pack_factor]   int32  (对称量化时可缺失)
    g_idx   : [in_features]                               int32  (act-order 时存在)

    反量化公式（非对称）：
        weight[i, j] = (unpack(qweight)[i, j] - (unpack(qzeros)[g, j] + 1)) * scales[g, j]
    对称（sym=True）：
        weight[i, j] = unpack(qweight)[i, j] * scales[g, j]
    """
    pack_factor = 32 // bits
    mask = (1 << bits) - 1

    # ── 解包 qweight → [in_features, out_features] int32 ──
    in_packed, out_features = qweight.shape
    in_features = in_packed * pack_factor
    w_int = torch.zeros(in_features, out_features, dtype=torch.int32)
    for i in range(pack_factor):
        w_int[i::pack_factor, :] = (qweight >> (bits * i)) & mask

    # ── 解包 qzeros → [num_groups, out_features] int32 ──
    if qzeros is not None:
        num_groups = qzeros.shape[0]
        z_int = torch.zeros(num_groups, out_features, dtype=torch.int32)
        for i in range(pack_factor):
            z_int[:, i::pack_factor] = (qzeros >> (bits * i)) & mask
    else:
        num_groups = scales.shape[0]
        z_int = torch.zeros(num_groups, out_features, dtype=torch.int32)

    # ── 展开 scales / zeros 到每一行 ──
    if g_idx is not None:
        # act-order：每行的 group 由 g_idx 决定
        scales_exp = scales[g_idx.long()]   # [in_features, out_features]
        zeros_exp  = z_int[g_idx.long()]    # [in_features, out_features]
    else:
        scales_exp = scales.repeat_interleave(group_size, dim=0)[:in_features]
        zeros_exp  = z_int.repeat_interleave(group_size, dim=0)[:in_features]

    scales_f = scales_exp.float()

    if sym:
        # 对称量化：零点固定为 0（权重以有符号整数表示）
        weight_f = w_int.float() * scales_f
    else:
        # 非对称量化：zeros_exp 存储的是 zero_point + 1（auto-gptq 约定）
        weight_f = (w_int.float() - (zeros_exp.float() + 1)) * scales_f

    # GPTQ 约定：weight 形状为 [in_features, out_features]，
    # PyTorch Linear 期望 [out_features, in_features]，需转置。
    return weight_f.t().contiguous()


def _load_model_from_checkpoint(route: ModelRoute):
    assert route.model_dir is not None and route.checkpoint_path is not None
    print(f"[INFO] 使用单文件 checkpoint 加载 HF 模型: {route.checkpoint_path}")

    config = AutoConfig.from_pretrained(route.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)

    raw_state_dict = _load_checkpoint_state_dict(route.checkpoint_path)
    normalized_state_dict = _normalize_state_dict(raw_state_dict, model)

    missing_keys, unexpected_keys = model.load_state_dict(
        normalized_state_dict,
        strict=False,
    )
    filtered_missing = [
        key
        for key in missing_keys
        if not _is_allowed_missing_key(key, model)
    ]
    if filtered_missing or unexpected_keys:
        problems = []
        if filtered_missing:
            problems.append(f"missing={filtered_missing[:8]}")
        if unexpected_keys:
            problems.append(f"unexpected={unexpected_keys[:8]}")
        raise RuntimeError(
            "单文件 checkpoint 与模型结构不匹配，请检查权重格式与模型配置。"
            + " | "
            + "; ".join(problems)
        )

    # 对 tied embedding 模型，单文件权重常只保存 embedding，不单独保存 lm_head。
    if hasattr(model, "tie_weights"):
        model.tie_weights()

    model.to(device=DEVICE, dtype=DTYPE)
    return model


def _load_checkpoint_state_dict(checkpoint_path):
    if checkpoint_path.suffix.lower() == ".safetensors":
        state_dict = load_safetensors_file(str(checkpoint_path))
    else:
        state_dict = torch.load(str(checkpoint_path), map_location="cpu")
    return _extract_state_dict(state_dict)


def _extract_state_dict(payload):
    if _looks_like_state_dict(payload):
        return payload

    if isinstance(payload, dict):
        for key in ("state_dict", "model", "model_state_dict", "module"):
            value = payload.get(key)
            if _looks_like_state_dict(value):
                return value

    raise ValueError("无法从 checkpoint 中提取 state_dict")


def _looks_like_state_dict(payload) -> bool:
    if not isinstance(payload, dict) or not payload:
        return False
    return all(isinstance(v, (torch.Tensor, torch.nn.Parameter)) for v in payload.values())


def _normalize_state_dict(state_dict, model) -> dict[str, torch.Tensor]:
    expected_keys = set(model.state_dict().keys())
    candidate_prefixes = ("", "module.", "module.model.", "model.module.", "model.")
    original_keys = list(state_dict.keys())

    best_prefix = ""
    best_score = -1
    for prefix in candidate_prefixes:
        score = 0
        for key in original_keys:
            normalized = key[len(prefix):] if prefix and key.startswith(prefix) else key
            if normalized in expected_keys:
                score += 1
        if score > best_score:
            best_prefix = prefix
            best_score = score

    if best_score <= 0:
        raise RuntimeError("checkpoint key 与当前模型结构完全不匹配，无法自动映射")

    normalized_state_dict = {}
    for key, value in state_dict.items():
        normalized = key[len(best_prefix):] if best_prefix and key.startswith(best_prefix) else key
        normalized_state_dict[normalized] = value
    return normalized_state_dict


def _is_allowed_missing_key(key: str, model) -> bool:
    if any(pattern in key for pattern in ("rotary_emb.inv_freq", "masked_bias", "attention.bias")):
        return True

    if key == "lm_head.weight" and getattr(model.config, "tie_word_embeddings", False):
        return True

    return False


def build_paged_context(
    model,
    num_blocks:         int  = NUM_BLOCKS,
    kv_compress_enable: bool = KV_COMPRESS_ENABLE,
    kv_max_len:         int  = KV_MAX_LEN,
    kv_budget:          int  = KV_BUDGET,
    kv_sink_size:       int  = KV_SINK_SIZE,
    kv_recent_size:     int  = KV_RECENT_SIZE,
) -> PagedAttentionContext:
    cfg          = model.config
    num_layers   = cfg.num_hidden_layers
    num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim     = cfg.hidden_size // cfg.num_attention_heads

    allocator = BlockAllocator(num_blocks)
    kv_pool   = KVCachePool(
        num_layers, num_blocks, num_kv_heads, head_dim,
        BLOCK_SIZE, DTYPE, DEVICE,
    )
    rope_fn = _resolve_rope_fn(model)

    mem_kv_gb = kv_pool.data.nbytes / 1e9
    print(
        f"[INFO] KV cache 已分配: {num_layers} 层 × {num_blocks} 块 "
        f"× block_size={BLOCK_SIZE} | 占用显存: {mem_kv_gb:.2f} GB"
    )

    compressor = None
    if kv_compress_enable:
        compressor = KVCompressor(
            max_seq_len = kv_max_len,
            budget      = kv_budget,
            sink_size   = kv_sink_size,
            recent_size = kv_recent_size,
        )
        print(
            f"[INFO] KV 压缩已启用: 触发阈值={kv_max_len} tokens, "
            f"保留预算={kv_budget} (sink={kv_sink_size}, recent={kv_recent_size}, "
            f"heavy_hitter={kv_budget - kv_sink_size - kv_recent_size})"
        )

    return PagedAttentionContext(kv_pool, allocator, rope_fn, kv_compressor=compressor)


def install_torch_compile_ffn(
    model,
    ctx=None,
    enabled: bool = False,
    mode: str = "max-autotune",
    dynamic: bool = True,
    fullgraph: bool = False,
    decode_only: bool = True,
):
    """
    使用 torch.compile 编译每层 FFN/MLP 子模块（默认关闭）。
    decode_only=True 时，仅在 decode 阶段启用 compiled FFN，prefill 走原始 FFN。
    """
    if not enabled:
        return model

    if not hasattr(torch, "compile"):
        print("[WARN] 当前 PyTorch 不支持 torch.compile，已跳过 FFN 编译")
        return model

    layers = _get_transformer_layers(model)
    compiled = 0
    skipped = 0
    failed = 0

    class _DecodeOnlyFFNWrapper(torch.nn.Module):
        def __init__(self, prefill_mod, decode_mod, runtime_ctx):
            super().__init__()
            self.prefill_mod = prefill_mod
            self.decode_mod = decode_mod
            self.runtime_ctx = runtime_ctx

        def forward(self, *args, **kwargs):
            if getattr(self.runtime_ctx, "is_prefill", True):
                return self.prefill_mod(*args, **kwargs)
            return self.decode_mod(*args, **kwargs)

    for idx, layer in enumerate(layers):
        target_attr = None
        for attr in ("mlp", "feed_forward", "ffn"):
            if hasattr(layer, attr):
                target_attr = attr
                break

        if target_attr is None:
            skipped += 1
            continue

        module = getattr(layer, target_attr)
        try:
            compiled_module = torch.compile(
                module,
                backend="inductor",
                mode=mode,
                dynamic=dynamic,
                fullgraph=fullgraph,
            )
            if decode_only and ctx is not None:
                wrapped = _DecodeOnlyFFNWrapper(module, compiled_module, ctx)
                setattr(layer, target_attr, wrapped)
            else:
                setattr(layer, target_attr, compiled_module)
            compiled += 1
        except Exception as exc:
            failed += 1
            print(f"[WARN] 第 {idx} 层 {target_attr} 编译失败，已回退原实现: {exc}")

    print(
        f"[INFO] torch.compile FFN: compiled={compiled}, skipped={skipped}, "
        f"failed={failed}, mode={mode}, dynamic={dynamic}, "
        f"fullgraph={fullgraph}, decode_only={decode_only}"
    )
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Fused SwiGLU：gate_proj + up_proj + silu + mul → 1 Triton kernel
# ──────────────────────────────────────────────────────────────────────────────

class _FusedSwiGLUWrapper(torch.nn.Module):
    """
    在 decode 阶段将 gate_proj + up_proj + silu + mul 融合。

    use_torch=False（默认）：使用自定义 Triton fused GEMV kernel，
        消除中间张量写回 HBM，输入 x 只读一次。
    use_torch=True：使用 F.linear + F.silu，依赖 cuBLAS GEMM，
        适合 batch size 较大或硬件 Tensor Core 利用率更高的场景。

    prefill 阶段两种模式均直接调用原始 MLP（序列较长，原生 GEMM 更高效）。
    """

    def __init__(self, mlp: torch.nn.Module, ctx: PagedAttentionContext, use_torch: bool = False):
        super().__init__()
        self.mlp       = mlp      # 原始 MLP（prefill 路径）
        self.ctx       = ctx
        self.use_torch = use_torch
        self.gate_proj = mlp.gate_proj
        self.up_proj   = mlp.up_proj
        self.down_proj = mlp.down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self.ctx, "is_prefill", True):
            return self.mlp(x)

        # decode 阶段：x 形状 [B, 1, H]
        bsz, _, hidden = x.shape
        x2 = x.view(bsz, hidden).to(dtype=torch.float16)  # [B, H]

        if self.use_torch:
            # torch 路径：F.linear 调用 cuBLAS，F.silu 内置激活
            gate = F.linear(x2, self.gate_proj.weight, getattr(self.gate_proj, "bias", None))
            up   = F.linear(x2, self.up_proj.weight,   getattr(self.up_proj,   "bias", None))
            mid  = F.silu(gate) * up
        else:
            mid = swiglu_fused_gemv(
                x2,
                self.gate_proj.weight,
                self.up_proj.weight,
                getattr(self.gate_proj, "bias", None),
                getattr(self.up_proj,   "bias", None),
            )  # [B, intermediate_size] fp16

        return self.down_proj(mid.unsqueeze(1))  # [B, 1, H]


def install_fused_swiglu(model, ctx: PagedAttentionContext, enabled: bool = False,
                         use_torch: bool = True) -> int:
    """
    将每层支持 SwiGLU 的 MLP 替换为 _FusedSwiGLUWrapper。
    要求 MLP 具有 gate_proj 和 up_proj 属性（Qwen/LLaMA 系列满足）。
    返回替换的层数。

    use_torch=True（默认）：使用 F.linear + F.silu，借助 cuBLAS，B≥4 时显著更快。
    use_torch=False：使用自定义 Triton fused GEMV kernel（仅 B=1~2 时相当）。
    """
    if not enabled:
        return 0

    layers   = _get_transformer_layers(model)
    replaced = 0
    for layer in layers:
        for attr in ("mlp", "feed_forward", "ffn"):
            if not hasattr(layer, attr):
                continue
            mlp = getattr(layer, attr)
            if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj")):
                continue
            setattr(layer, attr, _FusedSwiGLUWrapper(mlp, ctx, use_torch=use_torch))
            replaced += 1
            break

    return replaced


class _FusedRMSNormModule(torch.nn.Module):
    """
    用 Triton fused_rms_norm 替换 HF 模型的 RMSNorm 实现。
    保留 weight Parameter，与原始模块接口兼容。
    """

    def __init__(self, weight: torch.nn.Parameter, eps: float):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rms_norm(x, self.weight, self.eps)


def install_fused_rms_norm(model, enabled: bool = True) -> int:
    """
    将模型中所有 RMSNorm 层替换为 Triton 融合版本。
    替换 input_layernorm / post_attention_layernorm 及 model.norm。
    返回替换的层数；enabled=False 时直接返回 0。
    """
    if not enabled:
        return 0

    layers = _get_transformer_layers(model)
    replaced = 0

    for layer in layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, attr, None)
            if norm is None:
                continue
            eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
            setattr(layer, attr, _FusedRMSNormModule(norm.weight, eps))
            replaced += 1

    # 替换最终 norm（model.model.norm 或 model.norm）
    inner = model.model if hasattr(model, "model") else model
    final_norm = getattr(inner, "norm", None)
    if final_norm is not None and hasattr(final_norm, "weight"):
        eps = getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6))
        inner.norm = _FusedRMSNormModule(final_norm.weight, eps)
        replaced += 1

    return replaced


def install_fused_decode_ops(model, ctx: PagedAttentionContext, enabled: bool = False,
                             use_torch_linear: bool = True) -> None:
    """
    一键安装 decode 阶段两项算子融合优化：
      1. Fused SwiGLU  ── gate_proj + up_proj + silu + mul → 1 kernel
         use_torch_linear=False（默认）: 使用 Triton fused GEMV kernel
         use_torch_linear=True         : 使用 F.linear + F.silu (cuBLAS)
      2. Fused KV proj ── k_proj + v_proj → 1 F.linear（在 install_paged_attention
                          传入 fuse_kv=True 时自动启用，此处仅负责 SwiGLU）

    调用顺序：先 install_paged_attention(fuse_kv=enabled)，再调用本函数。
    """
    if not enabled:
        return

    n = install_fused_swiglu(model, ctx, enabled=True, use_torch=use_torch_linear)
    impl = "torch F.linear" if use_torch_linear else "Triton fused GEMV"
    print(f"[INFO] Fused SwiGLU 已安装: {n} 层（decode 路径，实现={impl}）")
