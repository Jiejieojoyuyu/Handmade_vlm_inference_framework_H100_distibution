# Profile 实验说明

本目录收录各类性能分析与对比脚本。所有命令均在项目根目录下执行：

```bash
cd /root/code/sii_project/baseline
```

---

## bench_cornerparallel_vs_serial.py

对比 **CornerParallel 对角流水** vs **batch=1 严格串行** 的端到端性能。

### 工作负载说明

- **Serial（基线）**：batch=1，每条 request 独立 prefill → decode，完全串行，无并发。
- **CornerParallel**：对角流水调度，稳态时每步合并 1 个 prefill（1000 token）+ 最多 4 个 decode request（decode stage 1..4）为一次前向传播。

```
稳态 step t：
  req t   → prefill  (1000 token)
  req t-1 → decode step 1
  req t-2 → decode step 2
  req t-3 → decode step 3
  req t-4 → decode step 4
```

### 复现命令

**快速验证（20 条 request）：**

```bash
# decode=5（流水线太短，几乎无收益）
python3 profile/bench_cornerparallel_vs_serial.py \
    --model_path ../../../Qwen2.5-0.5B-Instruct \
    --num_requests 20 \
    --max_batch_size 8

# decode=10（有明显收益，吞吐 +71%）
# 修改脚本顶部 TARGET_DECODE_TOKENS = 10，再运行：
python3 profile/bench_cornerparallel_vs_serial.py \
    --model_path ../../../Qwen2.5-0.5B-Instruct \
    --num_requests 20 \
    --max_batch_size 8

# decode=20（收益更大，吞吐 +150%）
# 修改脚本顶部 TARGET_DECODE_TOKENS = 20，再运行：
python3 profile/bench_cornerparallel_vs_serial.py \
    --model_path ../../../Qwen2.5-0.5B-Instruct \
    --num_requests 20 \
    --max_batch_size 8
```

**完整规模（99 条 request，decode=20，复现论文数据）：**

```bash
# 确认脚本顶部 TARGET_DECODE_TOKENS = 20
python3 profile/bench_cornerparallel_vs_serial.py \
    --model_path ../../../Qwen2.5-0.5B-Instruct \
    --num_requests 99 \
    --max_batch_size 8
```

### 参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model_path` | 必填 | 模型本地路径 |
| `--num_requests` | 20 | 合成 prompt 数量 |
| `--max_batch_size` | 8 | CornerParallel 最大并发 batch 大小（Serial 固定为 1） |
| `--num_blocks` | 4096 | Paged KV Cache 物理块总数 |
| `--output` | bench_cornerparallel_vs_serial.json | 结果保存路径 |

脚本顶部还有三个固定常量，修改它们可以调整工作负载：

```python
TARGET_PREFILL_TOKENS = 1000   # 每条 request 的 prefill 长度（token 数）
TARGET_DECODE_TOKENS  = 20     # 每条 request 的 decode 长度（max_new_tokens）
WINDOW_K              = 5      # cornerparallel_window_k，decode 并发数 = WINDOW_K - 1
```

### 实验结论

| decode 长度 | num_requests | 吞吐提升 | 总耗时改善 | 平均延迟改善 |
|---|---|---|---|---|
| decode=5 | 20 | -1%（无收益） | -1% | -5% |
| decode=10 | 20 | +71% | +42% | +23% |
| decode=20 | 20 | +150% | +59% | +45% |
| decode=20 | 99 | **+209%** | **+67%** | **+63%** |

- decode 越长、请求量越大，CornerParallel 收益越显著。
- 代价：峰值显存约增加一倍（流水线中同时维护更多处于不同阶段的 request）。
- decode 过短（≤5）时，Serial 的批量 prefill 效率反而更高，CornerParallel 无优势。

---

## bench_stream_parallel.py

对比单层 attention 的 mixed_mode（prefill+decode 混合批次）在 **CUDA stream 串行** vs **并行** 下的耗时。

```bash
python3 profile/bench_stream_parallel.py \
    --model_path ../../../Qwen2.5-0.5B-Instruct \
    --prefill_bsz 1 --decode_bsz 4 \
    --prefill_len 512 --decode_kv_len 256
```

---

## profile_decode_step.py / profile_operators.py

单步 decode / 各算子的 profiling 工具，直接运行查看帮助：

```bash
python3 profile/profile_decode_step.py --help
python3 profile/profile_operators.py --help
```
