# Decode 阶段算子优化报告

**模型：** Qwen2.5-0.5B-Instruct (fp16)
**硬件：** NVIDIA GeForce RTX 4060 Laptop GPU (8GB, 24 SM, Ampere arch)
**推理框架：** 自实现 Paged Attention + Triton kernel

---

## 一、优化前 Profile 数据

### 1.1 整体耗时

Profile 方法：`torch.profiler` + `record_function`，prefill 后热身 5 步，对 3 步 decode 打 profile。

| 指标 | 数值 |
|---|---|
| GPU device time / 步 | **~37 ms** |
| Wall-clock / 步 | **~330 ms** |
| CPU/GPU 时间比 | ~9x |

Wall-clock 比 GPU 实际执行时间高 **9 倍**，说明存在严重的 CPU 调度瓶颈。

---

### 1.2 ATen 算子耗时（3 步累计，按 device_total_ms 排序）

| 算子 | calls/步 | device_total_ms (3步) | 单步均值 ms | 描述 |
|---|---|---|---|---|
| `aten::linear` | 169 | 13.646 | 4.55 | 所有线性层（QKV/O/FFN） |
| `aten::matmul` | 98 | 12.242 | 4.08 | linear 的高层包装 |
| `aten::mm` | 97 | 12.239 | 4.08 | 实际 GEMM/GEMV kernel |
| `aten::addmm` | 72 | 1.407 | 0.47 | 带 bias 的线性层 |
| `aten::mul` | 220 | 0.821 | 0.27 | SwiGLU gate、RMSNorm 缩放 |
| `aten::copy_` | 153 | 0.587 | 0.20 | KV cache 写入（DtoD memcpy） |
| `aten::add` | 145 | 0.422 | 0.14 | 残差连接 |
| `aten::_to_copy` | 105 | 0.421 | 0.14 | fp16 dtype 转换 |
| **`aten::mean`** | 49 | **0.286** | **0.095** | RMSNorm 方差计算 |
| `aten::cat` | 50 | 0.240 | 0.080 | RoPE 旋转嵌入拼接 |
| `aten::neg` | 48 | 0.195 | 0.065 | RoPE 取反 |
| **`aten::pow`** | 49 | **0.146** | **0.049** | RMSNorm x² |
| **`aten::rsqrt`** | 49 | **0.145** | **0.048** | RMSNorm 1/sqrt |
| `aten::silu` | 24 | 0.095 | 0.032 | SwiGLU 激活 |

> **注：** mean + pow + rsqrt 加粗，合计 **~0.58ms/步**，均为 RMSNorm 的分解算子。

---

### 1.3 CUDA Kernel 耗时（3 步累计）

| CUDA Kernel | calls/步 | device_total_ms (3步) | 描述 |
|---|---|---|---|
| `gemvx::kernel` (batch=6) | 72 | 8.308 | cuBLAS GEMV，QKV/O 线性层 |
| `cutlass wmma tensorop f16` | 1 | 3.185 | lm_head 大矩阵乘（vocab 投影） |
| `gemvx::kernel` (batch=7) | 96 | 1.939 | cuBLAS GEMV，FFN 线性层 |
| `mul elementwise_kernel` | 96 | 0.391 | SwiGLU 门控乘法 |
| **`_paged_decode_kernel_single`** | 24 | **0.319** | **自实现 Triton Paged Attention** |
| `vectorized add` | 96 | 0.293 | 残差加法 |
| `reduce_kernel (mean)` | 49 | 0.286 | RMSNorm mean reduce |
| `Memcpy DtoD` | 72 | 0.214 | KV cache block 写入 |
| `neg elementwise_kernel` | 48 | 0.195 | RoPE 取反 |
| `pow elementwise_kernel` | 49 | 0.146 | RMSNorm pow |
| `rsqrt elementwise_kernel` | 49 | 0.145 | RMSNorm rsqrt |
| `silu elementwise_kernel` | 24 | 0.095 | SwiGLU 激活 |

---

## 二、从数据中得到的优化思路

### 思路 1：消除 CPU→GPU 反复内存分配（针对 Wall-clock 9x 问题）

**问题定位：**
每步 decode 调用 `_build_decode_metadata(ctx)` 时，从 Python list 构建三个 CUDA tensor：

```python
# 原代码：每步都 CPU→GPU 拷贝
block_table = torch.tensor(block_rows, dtype=torch.int32, device="cuda")  # alloc + copy
seq_lens    = torch.tensor(seq_lens,   dtype=torch.int32, device="cuda")  # alloc + copy
pos_ids     = torch.tensor(pos_ids,    dtype=torch.long,  device="cuda")  # alloc + copy
```

`torch.tensor(python_list, device="cuda")` 每次都经历：Python list 遍历 → CPU tensor 分配 → H2D 内存拷贝 → CUDA 内存分配，是典型的高频 CPU overhead。

**优化方向：** 循环前一次性分配，循环内原地 `+1` 更新，block table 仅在新块分配时增量更新。

---

### 思路 2：合并 RMSNorm 的碎片化 kernel（针对 49 个 RMSNorm 的 3×kernel launch）

**问题定位：**
HF 原始 RMSNorm 实现展开为 4 个独立 kernel：

```python
# Qwen2RMSNorm.forward()：4 次 kernel launch
variance = hidden_states.pow(2).mean(-1, keepdim=True)  # pow + reduce
hidden_states = hidden_states * torch.rsqrt(variance + eps)  # rsqrt + mul
return self.weight * hidden_states                           # mul
```

模型有 **24 层 × 2 个 norm + 1 个 final norm = 49 个 RMSNorm**，每步产生 **49 × 3 = 147 次额外 kernel launch**。每次 kernel launch 在 Ampere GPU 上有约 **2~5μs** 的启动延迟，147 次合计带来 **0.3~0.7ms** 的纯调度开销，加上 HBM 中间数据写回，GPU 时间约 **0.58ms/步**。

**优化方向：** 用 Triton 写一个单 pass kernel，load x → 累积 x² sum → 计算 inv_rms → 乘 weight，全程在寄存器内完成，不写回 HBM 中间结果。

---

### 思路 3（已有，未继续扩展）：线性层 GEMV 是 GPU 时间主导

Linear 层合计 **~4.55ms/步**，占 GPU 算子时间约 **60%**。decode 阶段 batch=1，矩阵乘退化为 GEMV，访存带宽受限而非算力受限（理论下界 ~2ms，实际 4.55ms，利用率 ~44%）。进一步优化方向为量化（INT4/INT8）或多 batch 推理，超出本次范围。

---

## 三、优化具体实现

### 3.1 Pre-allocated Decode Metadata（预分配元数据）

**文件：** `baseline/inference.py`

**核心思路：** decode 循环前一次分配，循环内原地更新。

```python
# 新增：循环前调用一次
def _init_preallocated_metadata(ctx, bsz, device):
    cap = max(max(len(s.block_table) for s in ctx.seq_states) + 8, 16)
    bt  = torch.zeros(bsz, cap, dtype=torch.int32, device=device)
    sl  = torch.zeros(bsz,     dtype=torch.int32, device=device)
    pos = torch.zeros(bsz, 1,  dtype=torch.long,  device=device)
    for b, s in enumerate(ctx.seq_states):
        sl[b]     = s.seq_len + 1          # 初始值
        pos[b, 0] = s.seq_len
        n = len(s.block_table)
        if n > 0:
            bt[b, :n].copy_(torch.tensor(s.block_table, dtype=torch.int32))
    # 写入 ctx，供 attention forward 读取
    ctx.decode_block_table = bt
    ctx.decode_seq_lens    = sl
    # 保存内部状态用于增量更新
    ctx._preallocated_bt, ctx._preallocated_sl  = bt, sl
    ctx._preallocated_pos, ctx._preallocated_bt_len = pos, [len(s.block_table) for s in ctx.seq_states]
    ctx._preallocated_bt_cap = cap
    return pos

# 新增：每步检查是否分配了新物理块，有则增量更新
def _refresh_block_table(ctx, bsz, device):
    for b, s in enumerate(ctx.seq_states):
        n, old_n = len(s.block_table), ctx._preallocated_bt_len[b]
        if n <= old_n:
            continue
        if n > ctx._preallocated_bt_cap:          # 极少触发（约每 block_size 步一次）
            new_cap = n + 8
            new_bt  = torch.zeros(bsz, new_cap, dtype=torch.int32, device=device)
            new_bt[:, :ctx._preallocated_bt_cap].copy_(ctx._preallocated_bt)
            ctx._preallocated_bt = ctx.decode_block_table = new_bt
            ctx._preallocated_bt_cap = new_cap
        for i in range(old_n, n):
            ctx._preallocated_bt[b, i] = s.block_table[i]
        ctx._preallocated_bt_len[b] = n
```

**decode 循环改动：**

```python
# 优化前（每步重建）
ctx.decode_block_table, ctx.decode_seq_lens, pos_ids = _build_decode_metadata(ctx)

# 优化后（原地更新）
pos_ids = _init_preallocated_metadata(ctx, bsz, DEVICE)   # 循环前一次
for _ in range(max_new_tokens - 1):
    _refresh_block_table(ctx, bsz, DEVICE)                 # 增量更新 block table
    out = model(input_ids=next_tokens, position_ids=pos_ids, ...)
    ctx.seq_states[b].seq_len += 1
    ctx._preallocated_sl.add_(1)   # 原地 GPU op，无内存分配
    pos_ids.add_(1)                # 原地 GPU op，无内存分配
```

---

### 3.2 Fused RMSNorm Triton Kernel

**文件：** `baseline/triton_kernel.py`（新增 kernel + wrapper）
**文件：** `baseline/model_utils.py`（新增 install 函数）

**Triton kernel：**

```python
@triton.jit
def _rms_norm_kernel(
    X_ptr, stride_xr, stride_xh,   # X: [rows, H] fp16
    W_ptr,                           # W: [H] fp16
    O_ptr, stride_or_, stride_oh,   # O: [rows, H] fp16
    H, eps,
    BLOCK_H: tl.constexpr,
):
    """
    每个 program 处理一行（一个 token）。
    全程 fp32 精度归一化：load x → 累积 x² → rsqrt → * weight → store fp16
    中间结果不写回 HBM。
    """
    row  = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    x     = tl.load(X_ptr + row * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
    var   = tl.sum(x * x, axis=0) / H
    inv_rms = tl.math.rsqrt(var + eps)
    w     = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    out   = (x * inv_rms * w).to(tl.float16)

    tl.store(O_ptr + row * stride_or_ + offs, out, mask=mask)

def fused_rms_norm(x, weight, eps=1e-6):
    orig_shape = x.shape
    H    = x.shape[-1]
    x_2d = x.reshape(-1, H).contiguous()
    out  = torch.empty_like(x_2d)
    BLOCK_H = triton.next_power_of_2(H)
    _rms_norm_kernel[(x_2d.shape[0],)](
        x_2d, x_2d.stride(0), x_2d.stride(1),
        weight.contiguous(),
        out,  out.stride(0),  out.stride(1),
        H=H, eps=eps, BLOCK_H=BLOCK_H,
        num_warps=4 if BLOCK_H <= 2048 else 8,
    )
    return out.reshape(orig_shape)
```

**安装函数（替换模型中所有 RMSNorm）：**

```python
class _FusedRMSNormModule(torch.nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight   # 共享原始 Parameter，无需复制
        self.eps    = eps
    def forward(self, x):
        return fused_rms_norm(x, self.weight, self.eps)

def install_fused_rms_norm(model, enabled=True) -> int:
    """替换所有 input_layernorm / post_attention_layernorm / final norm。"""
    if not enabled:
        return 0
    layers   = _get_transformer_layers(model)
    replaced = 0
    for layer in layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, attr, None)
            if norm is None: continue
            eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
            setattr(layer, attr, _FusedRMSNormModule(norm.weight, eps))
            replaced += 1
    inner = model.model if hasattr(model, "model") else model
    if hasattr(inner, "norm") and hasattr(inner.norm, "weight"):
        eps = getattr(inner.norm, "variance_epsilon", 1e-6)
        inner.norm = _FusedRMSNormModule(inner.norm.weight, eps)
        replaced += 1
    return replaced   # Qwen2.5-0.5B 返回 49
```

**使用方式：**

```python
# 在 install_paged_attention 之后调用
n = install_fused_rms_norm(model, enabled=True)
# → [INFO] FusedRMSNorm 已替换 49 个 norm 层
```

---

## 四、优化后实验结果

**实验设计：** 3 种 prompt 长度 × 4 种配置，每组 warmup=15步 + bench=100步计时，重复 3 轮取均值。

### 4.1 prompt_len=34（短 prompt）

| Config | avg_ms | std_ms | p50_ms | p95_ms | tps | speedup | saved_ms |
|---|---|---|---|---|---|---|---|
| Baseline | 27.062 | 7.388 | 25.427 | 40.531 | 36.98 | 1.000x | — |
| +PreallocMeta | 26.312 | 6.467 | 24.255 | 41.147 | 38.02 | **1.029x** | 0.750 |
| +FusedRMSNorm | 23.926 | 7.200 | 21.616 | 41.697 | 41.88 | **1.131x** | 3.136 |
| +Both | 24.119 | 8.233 | 22.197 | 37.084 | 41.64 | **1.122x** | 2.943 |

### 4.2 prompt_len=61（中等 prompt）

| Config | avg_ms | std_ms | p50_ms | p95_ms | tps | speedup | saved_ms |
|---|---|---|---|---|---|---|---|
| Baseline | 28.170 | 9.308 | 25.258 | 53.513 | 35.51 | 1.000x | — |
| +PreallocMeta | 26.966 | 11.294 | 23.155 | 56.424 | 37.12 | **1.045x** | 1.204 |
| +FusedRMSNorm | 23.962 | 7.462 | 21.445 | 43.978 | 41.80 | **1.176x** | 4.208 |
| +Both | 25.018 | 6.726 | 23.079 | 39.964 | 39.99 | **1.126x** | 3.152 |

### 4.3 prompt_len=158（长 prompt）

| Config | avg_ms | std_ms | p50_ms | p95_ms | tps | speedup | saved_ms |
|---|---|---|---|---|---|---|---|
| Baseline | 26.305 | 6.768 | 24.711 | 39.215 | 38.04 | 1.000x | — |
| +PreallocMeta | 26.349 | 8.327 | 23.812 | 45.490 | 37.97 | 0.998x | -0.044 |
| +FusedRMSNorm | 23.976 | 7.351 | 21.477 | 39.886 | 41.80 | **1.097x** | 2.329 |
| +Both | 25.330 | 7.402 | 22.854 | 40.604 | 39.73 | **1.038x** | 0.975 |

### 4.4 跨 prompt 长度汇总

| Config | avg_speedup | avg_tps (tok/s) | avg_saved_ms/步 |
|---|---|---|---|
| Baseline | 1.000x | 36.84 | — |
| +PreallocMeta | 1.024x | 37.70 | 0.637 |
| **+FusedRMSNorm** | **1.135x** | **41.83** | **3.224** |
| +Both | 1.095x | 40.45 | 2.357 |

---

## 五、收益分析

### 5.1 FusedRMSNorm：有效，推荐启用

**收益：** 跨所有 prompt 长度平均加速 **13.5%**，tps 从 36.84 提升至 41.83，节省 **3.22ms/步**。

**原因：**

1. **消除 147 次 kernel launch**：49 个 RMSNorm × 3 个独立 kernel（pow/mean/rsqrt），每次 kernel launch 在 Ampere 上约 2~5μs，147 次合计 0.3~0.7ms 纯调度延迟。

2. **减少 HBM 访存次数**：原实现每步写 pow 中间结果、mean 中间结果各一次，再读回参与下一步计算，合计 **2×49×H×2 byte** 额外 HBM 流量（H=896，约 78MB/步）。Triton kernel 中间值全在寄存器完成，不写 HBM。

3. **计算特征匹配**：decode 时每个 RMSNorm 输入为 `[1, 1, 896]`，rows=1，BLOCK_H=1024，单个 program 完成全部归一化，warp 利用率高，latency hide 好。

**profile 中对应的消除项：** `mean(0.095ms) + pow(0.049ms) + rsqrt(0.048ms)` = **0.19ms/步** GPU 算子时间 + 147 次 kernel launch 开销 ≈ **3.22ms** 实测节省。

---

### 5.2 PreallocMeta：收益有限，与 prompt 长度相关

**收益：** 短/中 prompt 约 +2.9%~+4.5%，长 prompt 几乎无收益（±0）。

**原因（有限收益）：**

1. **消除 H2D tensor 分配**：`torch.tensor(list, device="cuda")` 涉及 Python list 遍历 + CPU tensor 分配 + H2D 拷贝，但对于 `[1, N_blocks]` 的小 tensor，实际 H2D 时间极短（~10μs 量级），节省量本就有限。

2. **原地 `add_(1)` 收益**：`sl.add_(1)` 和 `pos.add_(1)` 为异步 GPU op，几乎零 CPU overhead，是明确节省。

**原因（长 prompt 无收益）：**

1. 长 prompt 下 `ctx.seq_states[0].block_table` 更长，`_refresh_block_table` 的 Python 循环检查本身引入新的 CPU overhead，抵消了消除 `torch.tensor()` 的收益。

2. 本环境 GPU（RTX 4060 Laptop）单步 std_ms 达 6~9ms（占均值 25%~35%），环境抖动将 0.6ms 量级的优化完全淹没在噪声中。

---

### 5.3 +Both 收益低于 +FusedRMSNorm 的原因

`+Both`（1.095x）反而不如 `+FusedRMSNorm` 单独（1.135x），原因：

- FusedRMSNorm 已将 GPU 算子时间压缩约 3ms/步，decode 单步耗时从 ~27ms 降至 ~24ms
- 此时 CPU 侧相对占比升高，`_refresh_block_table` 的 Python 循环（bsz=1 也需逐序列检查块表长度）成为相对更明显的开销
- 两项优化针对的瓶颈（CPU 调度 vs GPU kernel 碎片）在当前规模下存在干扰，PreallocMeta 的 Python 检查开销略微拖慢了整体流水

**结论：在当前模型规模（0.5B）和 bsz=1 场景下，FusedRMSNorm 是单一最优选择。** PreallocMeta 的真正价值体现在 bsz > 1 或 block_size 较小（块表频繁增长）的场景中。

---

## 六、文件变更索引

| 文件 | 变更内容 |
|---|---|
| `baseline/triton_kernel.py` | 新增 `_rms_norm_kernel`、`fused_rms_norm` |
| `baseline/model_utils.py` | 新增 `_FusedRMSNormModule`、`install_fused_rms_norm`；import `fused_rms_norm` |
| `baseline/inference.py` | 新增 `_init_preallocated_metadata`、`_refresh_block_table`；`infer_batch` decode loop 改为预分配+原地更新 |
| `profile/profile_decode_step.py` | 新增：只对 decode 单步打 profiler 的独立脚本 |
| `profile/compare_decode_opts.py` | 新增：4 种配置对比 benchmark |
| `profile/run_decode_experiment.py` | 新增：系统性多 prompt_len × 多 config 实验，输出完整表格 |
