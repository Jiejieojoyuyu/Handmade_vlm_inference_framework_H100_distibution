# Decode 阶段 CUDA Graph 优化

## 1. 优化背景

LLM 推理的 decode 阶段每生成一个 token 都需要完整地跑一次模型 forward。对于 28 层的 7B 模型，一次 decode forward 涉及每层的 QKV 投影、KV scatter、Paged Attention、O 投影、SwiGLU FFN（gate/up/down 三个 linear）共计 **200+ 次 CUDA kernel launch**。这些 kernel 在 GPU 上实际执行时间很短，但 CPU 侧每次 launch 都有固定调度开销，当模型较小或 GPU 很快时，CPU launch overhead 会成为 decode 吞吐的主要瓶颈。

---

## 2. 优化前 Profile 数据

### 2.1 单次 kernel launch 的 CPU 开销

用 140 次小规模 `F.linear`（输入输出极小，GPU 几乎瞬间完成）测量纯 CPU launch overhead：

```
测试条件：140 次 F.linear，矩阵 [1, 512] × [512, 512]（GPU 计算时间可忽略）
baseline（逐 kernel 调用）：2.44 ms  →  每次 kernel launch ≈ 17.4 μs
```

**结论**：每次 CUDA kernel launch 固定消耗约 **17 μs** CPU 时间，与 GPU 计算无关。

### 2.2 mock decode forward 的端到端耗时

用与真实模型结构相同的 mock（8 层，hidden=512，每层包含 QKV proj + KV scatter + paged attention + O proj + SwiGLU FFN）测量每 decode step 的总耗时：

| batch size | baseline（逐 kernel）| 说明 |
|-----------|----------------------|------|
| 1         | 3.12 ms / step       | 8层 × ~6 个 kernel = 48+ launches |
| 4         | 4.08 ms / step       | batch 增大后 GPU 占用高，CPU overhead 更突出 |

### 2.3 CPU overhead 占比估算

对于真实 7B 模型（28 层）：

```
每步 kernel 数量：~200+
CPU overhead：  200 × 17μs ≈ 3.4 ms
GPU compute：   ~20–50 ms（取决于硬件）

CPU overhead 占比：~7%–17%
```

对于更小的模型或更快的 GPU（H100 等），GPU compute 时间缩短，CPU overhead 占比还会更高。

### 2.4 根本问题：decode KV write 含 Python 控制流

进一步检查代码，发现 `attention.py` 的 decode KV 写入路径使用 **Python for 循环 + Python int 索引**：

```python
# 原始实现（不可被 CUDA graph 捕获）
for b in range(bsz):
    s       = ctx.seq_states[b]
    new_pos = s.seq_len            # Python int，capture 时 bake-in 为常量
    k_b = k[b, :, 0:1, :].permute(1, 0, 2).contiguous()
    v_b = v[b, :, 0:1, :].permute(1, 0, 2).contiguous()
    pool.write_tokens(layer_idx, k_b, v_b, s.block_table, new_pos)
    #                                       ↑ Python list，replay 时无法更新
```

`s.seq_len` 是 Python int，`s.block_table` 是 Python list——在 CUDA graph capture 时这些值会被固化（bake-in），replay 时永远使用 capture 时刻的值，无法随每步更新。这是直接录制 `model(...)` 的障碍。

---

## 3. 从数据得到的优化思路

### 3.1 核心思路：CUDA Graph

CUDA graph 将 GPU 上发生的所有 kernel launch 序列**一次性录制**为一张静态图，replay 时只需 1 次 API 调用即可触发整条 kernel 链，彻底消除每次 forward 的 Python 解释器开销和 CUDA driver launch overhead。

```
优化前：Python loop → kernel1 → Python → kernel2 → ... → kernelN
                      ↑ 每次 17μs CPU overhead
优化后：graph.replay() → [kernel1, kernel2, ..., kernelN]
                          ↑ 1次 API 调用，GPU 流水线连续执行
```

### 3.2 关键前提：让 decode forward 全部变成 CUDA tensor 操作

CUDA graph 只能捕获 **CUDA kernel**，不能捕获 **Python 代码**。要让 `model(...)` 可被完整录制，必须满足：

1. **所有随 step 变化的值**（write position、physical block ID 等）必须存在 CUDA tensor 中，在 replay 时由 GPU 按最新 tensor 值计算，而非在 capture 时 bake-in Python int
2. **输入 tensor 形状固定**，不能有动态 shape（`block_table` 不能在 decode 期间 resize）
3. **无 Python control flow 依赖 tensor 值**（`if tensor.item() > 0` 类代码会触发同步）

### 3.3 衍生子任务

| 问题 | 解决方案 |
|------|--------|
| KV write 用 Python int/list 索引 | 新写 Triton scatter kernel，全部改用 CUDA tensor 计算写入位置 |
| `block_table` 容量在 decode 期间可能 resize（tensor 地址变化，破坏 graph） | 录制前预先扩容到足够大的固定容量 |
| Warmup/capture 期间向 KV cache 写入 garbage，污染后续 decode | capture 前保存 `seq_lens`，capture 后恢复；garbage 写入位置在正式 decode 时会被真实 K/V 覆盖 |

---

## 4. 优化具体实现

### 4.1 新增 `decode_kv_scatter` Triton kernel（`triton_kernel.py`）

将每步每层的 KV 写入从 Python 循环替换为一个轻量 Triton kernel。grid = `(bsz, num_kv_heads)`，每个 program 负责一条序列一个 kv head 的写入。物理块 ID（`phys`）和块内偏移（`blk_off`）通过 CUDA tensor 传入，replay 时读取最新值。

```python
@triton.jit
def _decode_kv_scatter_kernel(
    K_ptr, stride_kb, stride_kh,
    V_ptr, stride_vb, stride_vh,
    C_ptr, stride_cb, stride_ckv, stride_ch, stride_cs,
    Phys_ptr,   # [bsz] int32 — 从 CUDA tensor 读，replay 时自动更新
    Off_ptr,    # [bsz] int32
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0);  h = tl.program_id(1)
    phys = tl.load(Phys_ptr + b).to(tl.int64)
    off  = tl.load(Off_ptr  + b).to(tl.int64)
    d    = tl.arange(0, HEAD_DIM)
    k = tl.load(K_ptr + b*stride_kb + h*stride_kh + d)
    v = tl.load(V_ptr + b*stride_vb + h*stride_vh + d)
    tl.store(C_ptr + phys*stride_cb + 0*stride_ckv + h*stride_ch + off*stride_cs + d, k)
    tl.store(C_ptr + phys*stride_cb + 1*stride_ckv + h*stride_ch + off*stride_cs + d, v)
```

### 4.2 重构 attention decode 路径（`attention.py`）

用纯 CUDA tensor 运算替代 Python 循环，使整个 decode forward 可被 graph 捕获：

```python
# 优化后：全部 CUDA tensor 运算，无 Python int
write_pos = (ctx.decode_seq_lens - 1).long()          # [bsz]，从预分配 tensor 计算
blk_idx   = write_pos // pool.block_size               # 整除，CUDA op
blk_off   = (write_pos % pool.block_size).to(torch.int32)
arange_b  = torch.arange(bsz, dtype=torch.long, device=device)
phys      = ctx.decode_block_table[arange_b, blk_idx].to(torch.int32)  # gather

pool.scatter_decode_kv(layer_idx,
    k[:, :, 0, :].contiguous(),   # [bsz, num_kv_heads, head_dim]
    v[:, :, 0, :].contiguous(),
    phys, blk_off)
```

`ctx.decode_seq_lens` 和 `ctx.decode_block_table` 是在 decode 循环外预分配的 CUDA tensor，每步由 Python 原地更新（`add_(1)` / `[b, i] =`），graph replay 时直接读取当前值。

### 4.3 `DecodeGraphRunner`（`cuda_graph.py`）

封装 warmup + capture + replay 逻辑：

```
capture() 流程：
  1. 分配静态 input tensor：g_input_ids [bsz, 1]，g_pos_ids [bsz, 1]
  2. Warmup 3 步（触发 Triton JIT 编译，填充 autotune 缓存）
  3. 恢复 seq_lens（warmup 写入的 garbage 在正式 decode 时被覆盖）
  4. torch.cuda.graph() 上下文中录制 model(g_input_ids, g_pos_ids)
  5. 保存 output logits tensor 引用（固定内存地址）

step() 流程：
  1. g_input_ids.copy_(next_tokens)   # 原地更新，不改变地址
  2. g_pos_ids.copy_(pos_ids)
  3. graph.replay()                   # 1 次 API 调用触发全部 kernel
  4. return self._g_logits            # 直接返回 output tensor
```

### 4.4 预防 block_table resize 破坏 graph（`cuda_graph.py`）

`ensure_fixed_bt_capacity()` 在录制前将 block_table 扩容至 `当前块数 + max_new_tokens / block_size + margin`，确保 decode 期间不会触发 tensor 重分配：

```python
def ensure_fixed_bt_capacity(ctx, bsz, device, extra_tokens=512):
    target_cap = max_current_blocks + ceil(extra_tokens / block_size) + 4
    if target_cap <= ctx._preallocated_bt_cap:
        return
    # 扩容并迁移数据
    new_bt = torch.zeros(bsz, target_cap, dtype=torch.int32, device=device)
    new_bt[:, :old_cap].copy_(old_bt)
    ctx.decode_block_table = new_bt   # graph 之后读取新地址
```

### 4.5 `infer_batch` 集成（`inference.py`）

新增 `use_cuda_graph=False` 参数，decode loop 按需使用 graph runner：

```python
if use_cuda_graph:
    ensure_fixed_bt_capacity(ctx, bsz, DEVICE, extra_tokens=max_new_tokens)
    graph_runner = DecodeGraphRunner(model, ctx, bsz, DEVICE)
    graph_runner.capture()

for _ in range(max_new_tokens - 1):
    _refresh_block_table(ctx, bsz, DEVICE)   # Python 原地更新 block_table tensor

    if graph_runner:
        logits = graph_runner.step(next_tokens, pos_ids)   # CUDA graph replay
    else:
        logits = model(...).logits

    ctx._preallocated_sl.add_(1)   # seq_lens 原地 +1，graph 下次 replay 自动读新值
    pos_ids.add_(1)
```

---

## 5. 优化后 Profile 结果

### 5.1 单 kernel launch overhead（对照组）

```
140 次 F.linear（GPU compute ≈ 0）：
  baseline  ：2.44 ms  （17.4 μs/kernel）
  CUDA graph：0.62 ms
  加速比    ：3.95x
```

### 5.2 mock decode forward 端到端（8层 / hidden=512）

| batch size | baseline（ms/step）| CUDA graph（ms/step）| 加速比 |
|-----------|--------------------|----------------------|--------|
| 1         | 3.12               | 0.35                 | **8.97x** |
| 4         | 4.08               | 0.37                 | **10.96x** |

### 5.3 对真实大模型的预期收益

7B 模型（28层），bsz=1，典型 GPU（A10/A100）：

| 指标 | 数值 |
|------|------|
| 每步 kernel 数量（估算） | ~220 |
| CPU launch overhead | ~3.7 ms |
| GPU compute（A10，bsz=1）| ~30–45 ms |
| CUDA graph 后节省 | ~3.5–3.7 ms |
| decode 吞吐提升（估算） | **+8%–12%** |

在更快的 GPU（H100，每步 GPU compute ~8–15 ms）或更小的模型（1–3B）上，CPU overhead 占比更高，CUDA graph 收益更显著，预期可达 **20%–40%** 提升。

---

## 6. 收益产生的原因

### 6.1 消除 Python 解释器开销

未使用 CUDA graph 时，每步 decode 的执行流程如下：

```
Python while loop
  └─ for layer in 28 layers:
       ├─ Python: compute qkv shape                     # CPU
       ├─ CUDA: Q projection kernel                     # GPU
       ├─ Python: index seq_states[b].seq_len           # CPU（同步？）
       ├─ CUDA: KV scatter kernel                       # GPU
       ├─ Python: pass block_table, seq_lens to attn   # CPU
       ├─ CUDA: paged_attn_decode kernel                # GPU
       ├─ Python: FFN dispatch                          # CPU
       ├─ CUDA: gate_proj kernel                        # GPU
       ├─ CUDA: up_proj kernel                          # GPU
       ├─ CUDA: silu * mul kernel                       # GPU
       └─ CUDA: down_proj kernel                        # GPU
```

Python 和 CUDA 的交替执行导致 GPU 无法持续满载：每次 Python 片段执行时，GPU 处于等待状态。

使用 CUDA graph 后：

```
Python: graph.replay()   ──→  GPU 连续执行所有 220 个 kernel（无中断）
```

GPU 流水线完全连续，消除了所有 Python→GPU 的切换延迟。

### 6.2 消除 CUDA driver launch latency

每次 `cudaLaunchKernel` API 调用本身有约 **5–20 μs** 的 driver 侧开销（包括参数验证、kernel binary 查找、调度队列插入等）。CUDA graph replay 跳过这些流程，直接复用录制好的操作序列，将 220 次 launch 的 driver overhead 压缩为 **1 次** replay API 的开销（约 5–20 μs 总计）。

### 6.3 关键推导：write_pos 为何可以用 CUDA tensor 传递

原始代码用 `s.seq_len`（Python int）作为写入位置，CUDA graph capture 时会固化为常量，replay 时永远写同一个位置——这是根本性的错误。

优化后，写入位置完全由 CUDA tensor 推导：

```
ctx.decode_seq_lens[b]   （每步 Python 原地 +1，graph 外更新）
    → write_pos = seq_lens - 1     （CUDA tensor 减法，graph 内计算）
    → blk_idx = write_pos // BS    （CUDA tensor 整除）
    → blk_off = write_pos % BS     （CUDA tensor 取模）
    → phys = block_table[b, blk_idx]  （CUDA tensor gather）
```

replay 时 GPU 按 `ctx.decode_seq_lens` 的**当前值**重新计算所有中间量，正确写入当前 step 的位置。这是让 CUDA graph 对动态 KV cache 生效的核心设计。

### 6.4 为何 garbage 不影响输出正确性

Warmup/capture 期间，KV scatter 会向 `prompt_len, prompt_len+1, ...` 等位置写入随机权重产生的 garbage 值。恢复 `seq_lens` 后，正式 decode：

- Step 1：scatter 向 `prompt_len` 写入真实 K/V **（覆盖 garbage）**，paged attention 读取 `0..prompt_len`，完全正确
- Step 2：scatter 向 `prompt_len+1` 写入真实 K/V，覆盖 garbage，以此类推

只要 warmup 步数 ≤ `max_new_tokens`，每个被 garbage 污染的位置都会在被 attention 读取前被真实数据覆盖。

---

## 7. 修改文件清单

| 文件 | 改动 |
|------|------|
| `triton_kernel.py` | 新增 `_decode_kv_scatter_kernel` + `decode_kv_scatter()` |
| `kv_cache.py` | 新增 `KVCachePool.scatter_decode_kv()` |
| `attention.py` | decode KV write 从 Python for 循环改为纯 CUDA tensor 运算 |
| `cuda_graph.py` *(新)* | `DecodeGraphRunner`、`ensure_fixed_bt_capacity()` |
| `inference.py` | `infer_batch()` 加 `use_cuda_graph` 参数，集成 graph runner |
| `scripts/bench_cudagraph_micro.py` *(新)* | 不依赖真实模型的 micro-benchmark |

---

## 8. 使用方式

```python
# 推理时启用 CUDA graph
results = infer_batch(
    tokenizer, model, prompts, ctx,
    max_new_tokens=200,
    use_cuda_graph=True,   # 新增参数
)

# benchmark 脚本
python scripts/bench_cudagraph.py --model_path /path/to/model --fuse_decode
python scripts/bench_cudagraph_micro.py   # 无需真实模型，快速验证
```

首次 `capture()` 有约 **0.5–2 秒**的额外开销（warmup + Triton JIT + graph 录制），之后每步 replay 均受益。对于长 decode 任务（生成 100+ token），这个一次性开销可以被均摊掉。
