# Mixed-Mode Attention CUDA Stream 并行优化报告

**模型：** Qwen2.5-0.5B-Instruct (fp16)
**硬件：** NVIDIA GeForce RTX 4060 Laptop GPU (8GB, 24 SM, Ampere arch)
**推理框架：** 自实现 Paged Attention + Triton kernel

---

## 一、背景

### 1.1 Mixed-Mode Attention 是什么

在连续批处理（continuous batching）中，一个 batch 可能同时包含：

- **Prefill 序列**：正在处理 prompt，需要对整个上下文做 causal self-attention
- **Decode 序列**：已完成 prefill，每步只生成 1 个 token，通过 paged attention 读取 KV cache

这种混合执行称为 **mixed_mode**，由 CornerParallel 等调度策略触发。

### 1.2 原始实现的串行问题

原始 `_make_paged_forward` 中，mixed_mode 的 attention 计算是：

```
默认 CUDA stream
│
├─ [Python for-loop] 写 prefill KV cache     ← O(prefill_len × prefill_bsz) 次 Python 迭代
├─ FlashAttention (prefill)
│
├─ [Python for-loop] 写 decode KV cache      ← O(decode_bsz) 次 Python 迭代
└─ PagedAttention (decode)
```

**两个 attention kernel 全部串行**，且 KV cache 写入充斥大量 Python 循环，
即使用了 `with torch.cuda.stream(s)` 包裹，Python for-loop 也不会并行——
`with` 语句只改变 CUDA kernel 提交到哪个 stream，CPU 侧代码仍然顺序执行。

---

## 二、优化方案

### 2.1 思路

目标：让 prefill attention 和 decode attention 在 GPU 上**真正并发**执行。

要实现真正的 GPU 并发，需满足两个条件：

1. **KV cache 写入改为向量化 CUDA kernel**，消除 Python for-loop，使 GPU 关键路径上没有 CPU 侧阻塞
2. **两路 stream 正确同步**，保证 QKV 投影完成后才并发，结果合并前两路都已完成

### 2.2 新增：Prefill KV Scatter Triton Kernel

原来 prefill KV 写入是逐 token Python 循环（`write_tokens`），O(prefill_len × prefill_bsz) 次迭代：

```python
# 旧方案：O(seq_len) Python 循环
for local_idx, b in enumerate(prefill_ids):
    for chunk in tokens:
        pool.write_tokens(layer_idx, k_chunk, v_chunk, block_table, pos)
```

新增 `prefill_kv_scatter`（`triton_kernel.py`）：

```
grid = (total_tokens, num_kv_heads)
每个线程块负责一个 (token, head) 对：
  src_seq, src_tok → 从 k_prefill/v_prefill 读数据
  dst_phys, dst_off → 写入对应物理块
```

一次 kernel launch 写完所有 prefill 序列的全部 token，无 Python 循环。

索引张量 `(src_seq, src_tok, dst_phys, dst_off)` 由 CPU 侧在 `can_stream` 分支预计算，
内层用 `torch.arange` + tensor 索引向量化，CPU 侧只有 O(prefill_bsz) 次 Python 循环。

### 2.3 Decode 侧同样向量化

Decode KV 写入改用已有的 `scatter_decode_kv`（Triton kernel），
原来的 `write_tokens` + Python 循环被替换为一次 kernel launch：

```python
# 旧方案
for local_idx, b in enumerate(decode_ids):
    pool.write_tokens(layer_idx, k_b, v_b, s.block_table, new_pos)

# 新方案：预计算索引，一次 scatter
pool.scatter_decode_kv(layer_idx, k_dec_new, v_dec_new, dec_phys, dec_blk_off)
```

### 2.4 正确的 CUDA Stream 同步顺序

```
默认 stream
│  QKV 投影（q_proj / k_proj / v_proj）
│
├─ prefill_stream.wait_stream(default)    ← 确保 QKV 已提交
├─ decode_stream.wait_stream(default)
│
├─ prefill_stream:                        ┐
│    prefill_kv_scatter (Triton)          │ 真正并发
│    FlashAttention                       │
│                                         │
├─ decode_stream:                         │
│    scatter_decode_kv (Triton)           │
│    paged_attn_decode (Triton)           ┘
│
├─ default.wait_stream(prefill_stream)    ← 等两路完成
├─ default.wait_stream(decode_stream)
│
└─ 结果合并：out[prefill_ids] / out[decode_ids]
```

**正确性关键**：
- `prefill_stream` 和 `decode_stream` 分别写入**不同序列的物理块**，无数据竞争
- `wait_stream` 保证内存可见性，不依赖隐式顺序

### 2.5 涉及的文件改动

| 文件 | 改动内容 |
|------|---------|
| `triton_kernel.py` | 新增 `_prefill_kv_scatter_kernel` + `prefill_kv_scatter()` |
| `kv_cache.py` | 新增 `KVCachePool.write_prefill_batch()` |
| `attention.py` | `PagedAttentionContext` 新增两个 CUDA stream 和 `stream_parallel_attn` 标志；重写 `can_stream` 路径 |
| `dynamic_batching.py` | `DynamicBatchEngine` 透传 `stream_parallel_attn` 参数 |

启用方式：

```python
install_paged_attention(model, ctx, stream_parallel_attn=True)
```

---

## 三、实验结果

**测试方法**：`profile/bench_stream_parallel.py`，warmup=10，repeats=100，同一模型权重，
串行/并行路径均为完整 forward pass（28 层，每层均为 mixed_mode attention）。

### 第一版（有 Python 循环的 stream 并行）

用 `with torch.cuda.stream(s)` 包裹，但 KV 写入仍是 Python for-loop：

| 配置 | 串行 mean | 并行 mean | 加速比 | 说明 |
|------|-----------|-----------|--------|------|
| prefill×1/256tok + decode×4/128kv | 107 ms | 110 ms | 0.975x | 无收益 |
| prefill×2/512tok + decode×6/256kv | 509 ms | 256 ms | 1.99x | 高方差 p95=3033ms |
| prefill×1/1024tok + decode×7/512kv | 527 ms | 965 ms | 0.55x | 反而更慢 |

结论：效果不稳定，大序列反而更慢，根本原因是 Python 循环阻塞了真正的 GPU overlap。

### 第二版（纯 Triton kernel，无 Python 循环）

| 配置 | 串行 mean | 并行 mean | 加速比 | p95 串行 | p95 并行 |
|------|-----------|-----------|--------|---------|---------|
| prefill×1/256tok + decode×4/128kv | 109 ms | 90 ms | **1.21x** | 133 ms | 106 ms |
| prefill×2/512tok + decode×6/256kv | 297 ms | 215 ms | **1.39x** | 334 ms | 228 ms |
| prefill×1/1024tok + decode×7/512kv | 508 ms | 450 ms | **1.13x** | 551 ms | 519 ms |

所有配置均稳定有收益，方差显著降低。

---

## 四、结论

### 4.1 核心结论

| 问题 | 原因 | 解法 |
|------|------|------|
| `with torch.cuda.stream(s)` 无效 | Python for-loop 在 CPU 串行执行，GPU kernel 提交虽在不同 stream 但 CPU 是瓶颈 | 将 KV 写入下沉到 Triton kernel，消除 Python 循环 |
| 大序列反而更慢 | Python 循环 O(prefill_len) 随序列增长，stream 切换 overhead 固定，总 overhead 超过 overlap 收益 | 同上 |
| 方差高（p95 >> mean）| CPU 端 GC / 偶发 Python overhead 不稳定 | 减少 Python 对象创建，关键路径下沉到 kernel |

### 4.2 收益来源分析

RTX 4060 Laptop（24 SM）在 mixed_mode 下的收益来源：

- **Prefill attention（FlashAttention）**：compute-bound，占用大量 SM
- **Decode attention（PagedAttention）**：memory-bandwidth-bound，SM 占用率低

两者并发时，decode 的 memory 访问可以填满 prefill 占用 SM 之外的 memory controller 空闲时隙，实现真正的资源复用。

理论上 SM 越多（如 H100 的 132 SM）、prefill 序列越短（SM 未饱和），overlap 收益越大。

### 4.3 适用场景

| 场景 | 推荐 |
|------|------|
| CornerParallel 调度（固定长度流量）| ✅ 强烈推荐开启 |
| 连续批处理 mixed_mode 步 | ✅ 推荐开启 |
| 纯 prefill 或纯 decode 步 | 无影响（`can_stream` 条件不满足，走串行路径）|
| CUDA graph 捕获阶段 | ❌ 不兼容，须关闭 |

### 4.4 局限性

1. **SM 饱和时无收益**：prefill 序列极长时 FlashAttention 本身已占满所有 SM，decode 无处并发
2. **block_table 构建仍有小循环**：`bt_padded` 的构建是 O(decode_bsz) 的 Python 循环，在 decode_bsz 极大时可进一步优化为向量化操作
3. **不支持 CUDA graph**：stream 并行路径中存在动态 shape 的索引张量构建，无法被 CUDA graph 捕获
