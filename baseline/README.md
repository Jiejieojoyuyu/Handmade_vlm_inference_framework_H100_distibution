# SII Project 运行指南

本项目包含两部分：

- `baseline/`：单卡推理基线与动态批处理实验，优先使用这里的 3 个入口脚本。
- `H100-4/`：单机多卡推理服务，核心入口是 `H100-4/h1004/service.py`，启动脚本是 `H100-4/scripts/serve.py`。

以下说明面向提交和评测，所有命令都假定在仓库根目录 `sii_project/` 下执行，不依赖作者机器的绝对路径。

## 1. 最短运行流程

### 1.1 环境

推荐环境：

- Conda 环境：`vllmpy12`
- GPU：本地可用单卡做 smoke test；正式多卡服务在 4xH100 上运行

进入项目根目录后：

```bash
conda activate vllmpy12
cd sii_project
```

如果是新环境，可先安装 baseline 依赖：

```bash
pip install -r baseline/requirements.txt
```

建议先设置两个变量：

```bash
export MODEL_PATH=/path/to/your/hf_model_dir
export PROMPT_FILE=baseline/prompts.jsonl
```

说明：

- `MODEL_PATH` 需要指向 Hugging Face 模型目录、HF 单文件 checkpoint，或 GGUF 文件/目录。
- 当前仓库里 `simple_dynamic_batch_benchmark.py` 仅支持 HF 模型。
- `benchmark.py` 与 `baseline_inference.py` 同时支持 HF 和 GGUF 自动路由。

### 1.2 本机优先验证：`simple_dynamic_batch_benchmark.py`

这是 baseline 中最核心的 batch 推理组件，也是本次优先保证可运行的脚本。

本地 4060 8G 建议先做小规模 smoke test：

```bash
python baseline/simple_dynamic_batch_benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file "$PROMPT_FILE" \
  --num_prompts 2 \
  --warmup_prompts 1 \
  --max_new_tokens 16 \
  --max_batch_size 1 \
  --output baseline/results_simple_dynamic_batch_smoke.json
```

如果你的本机模型就是仓库同级目录的 `model/`，可直接这样跑：

```bash
export MODEL_PATH=../model
python baseline/simple_dynamic_batch_benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --num_prompts 2 \
  --warmup_prompts 1 \
  --max_new_tokens 16 \
  --max_batch_size 1 \
  --output baseline/results_simple_dynamic_batch_smoke.json
```

正式 benchmark 示例：

```bash
python baseline/simple_dynamic_batch_benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --warmup_prompts 1 \
  --max_new_tokens 64 \
  --auto_batch_size \
  --output baseline/results_simple_dynamic_batch.json
```

常用参数：

- `--prompt_file`：输入 `jsonl`，每行形如 `{"prompt": "..."}`。
- `--num_prompts`：只取前 N 条，适合本地快速验证。
- `--warmup_prompts`：先预热前 N 条，不计入正式结果。
- `--max_batch_size`：动态 batch 上限；设为 `0` 或配合 `--auto_batch_size` 可自动估计。
- `--max_batch_prefill_tokens`：单次准入的 prompt token 总预算。
- `--disable_fuse_decode`：关闭 decode 融合算子，便于 A/B。
- `--flash_prefill`：开启 Triton flash prefill。
- `--kv_compress`：开启 KV 压缩。
- `--output`：输出 JSON 文件。

### 1.3 基础推理：`baseline_inference.py`

这是简单推理入口，适合检查模型加载、PagedAttention 替换、输出文本是否正常。

直接传 prompt：

```bash
python baseline/baseline_inference.py \
  --model_path "$MODEL_PATH" \
  --prompts "请解释 KV Cache 的作用。"
```

从文件读 prompt：

```bash
python baseline/baseline_inference.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/simple_prompt_tests/prompts_small5.jsonl
```

常用可选项：

- `--fuse_decode`
- `--flash_prefill`
- `--compile_ffn`
- `--kv_compress`
- `--quantization fp16|int8|int4|gptq|awq`

### 1.4 基础基准：`benchmark.py`

这是简单 benchmark 入口，输出整体吞吐、TTFT、P95 延迟、峰值显存等指标。

```bash
python baseline/benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --max_new_tokens 64 \
  --output baseline/results_baseline.json
```

如果需要对 instruct 模型启用 chat template：

```bash
python baseline/benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --max_new_tokens 64 \
  --use_chat_template \
  --output baseline/results_baseline_chat.json
```

### 1.5 H100-4 服务启动

`H100-4` 的服务核心入口在：

- `H100-4/h1004/service.py`：HTTP/SSE 接口定义
- `H100-4/scripts/serve.py`：启动脚本

配置文件位置：

- `H100-4/configs/qwen2_1.5b_local.yaml`
- `H100-4/configs/qwen3_122b_4xh100.yaml`
- `H100-4/configs/qwen3_122b_4xh100_latency.yaml`

运行前必须先检查 YAML 里的 `model.path`，改成你机器上的模型目录。

本地单卡 smoke：

```bash
torchrun --nproc_per_node=1 \
  H100-4/scripts/serve.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml
```

如果 `torchrun` 在 conda 环境内：

```bash
conda run -n vllmpy12 torchrun --nproc_per_node=1 \
  H100-4/scripts/serve.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml
```

4xH100 正式启动：

```bash
torchrun --nproc_per_node=4 \
  H100-4/scripts/serve.py \
  --config H100-4/configs/qwen3_122b_4xh100.yaml
```

延迟优先配置：

```bash
torchrun --nproc_per_node=4 \
  H100-4/scripts/serve.py \
  --config H100-4/configs/qwen3_122b_4xh100_latency.yaml
```

服务启动后可检查：

```bash
curl -s http://127.0.0.1:8010/healthz
```

非流式请求示例：

```bash
curl -s http://127.0.0.1:8010/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "请解释分页注意力的作用。",
    "max_new_tokens": 64,
    "stream": false,
    "use_chat_template": true,
    "stop_token_ids": [],
    "stop_strings": ["用户：", "assistant:", "user:", "<think>", "</think>"],
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 0
  }'
```

脚本方式调用 API：

```bash
python H100-4/scripts/api_generate.py \
  --prompt "请解释分页注意力的作用。"
```

## 2. 目录与核心代码位置

### 2.1 `baseline/`

优先关注这些文件：

- `baseline/simple_dynamic_batch_benchmark.py`：最核心的 prompt 文件 batch 推理与简化动态批 benchmark。
- `baseline/benchmark.py`：简单吞吐/延迟 benchmark。
- `baseline/baseline_inference.py`：简单推理入口。
- `baseline/profile/`：profiling 与算子分析工具。

核心实现位置：

- `baseline/backend_router.py`：模型路径自动识别，区分 HF 与 GGUF。
- `baseline/model_utils.py`：模型加载、量化加载、PagedAttention 上下文构建。
- `baseline/attention.py`：`PagedAttentionContext` 与 attention 替换逻辑。
- `baseline/kv_cache.py`：block allocator、KV cache pool、sequence state。
- `baseline/triton_kernel.py`：Triton decode kernel 与相关融合算子。
- `baseline/quant_linear.py`：GPTQ/AWQ 等量化线性层支持。
- `baseline/inference.py`：prefill + decode 主推理循环。
- `baseline/dynamic_batching.py`：连续动态批处理引擎。
- `baseline/kv_compress.py`：KV 压缩实现。
- `baseline/gguf_backend.py`：GGUF / llama.cpp 后端封装。
- `baseline/token_cache.py`：prompt token 缓存。

### 2.2 `H100-4/`

优先关注这些文件：

- `H100-4/h1004/service.py`：服务 API 定义，含 `/healthz`、`/metrics`、`/v1/generate`、SSE。
- `H100-4/scripts/serve.py`：server 启动入口。
- `H100-4/configs/*.yaml`：部署配置。

核心实现位置：

- `H100-4/h1004/runtime.py`：Qwen runtime。
- `H100-4/h1004/scheduler.py`：连续调度、请求提交、流式事件输出。
- `H100-4/h1004/paged_kv.py`：Paged KV Cache。
- `H100-4/h1004/kv_compress.py`：KV 压缩。
- `H100-4/h1004/tp_layers.py`：张量并行相关层。
- `H100-4/h1004/triton_ops.py`：Triton 算子。
- `H100-4/h1004/weights.py`：权重加载。
- `H100-4/h1004/config.py`：配置解析与校验。
- `H100-4/h1004/distributed.py`：分布式上下文。

## 3. 各功能的明确运行方式

### 3.1 Baseline 动态 batch

最小可运行命令：

```bash
python baseline/simple_dynamic_batch_benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --num_prompts 2 \
  --max_new_tokens 16 \
  --max_batch_size 1 \
  --output baseline/results_simple_dynamic_batch_smoke.json
```

标准命令：

```bash
python baseline/simple_dynamic_batch_benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --warmup_prompts 1 \
  --max_new_tokens 64 \
  --auto_batch_size \
  --output baseline/results_simple_dynamic_batch.json
```

### 3.2 Baseline 简单推理

```bash
python baseline/baseline_inference.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/simple_prompt_tests/prompts_small5.jsonl
```

### 3.3 Baseline 简单 benchmark

```bash
python baseline/benchmark.py \
  --model_path "$MODEL_PATH" \
  --prompt_file baseline/prompts.jsonl \
  --max_new_tokens 64 \
  --output baseline/results_baseline.json
```

### 3.4 Baseline profile

单实现 profiling：

```bash
python baseline/profile/profile_operators.py \
  --model_path "$MODEL_PATH" \
  --run_name baseline_profile \
  --warmup_prompts 1 \
  --profile_prompts 2 \
  --max_new_tokens 16
```

多实现横向对比：

```bash
python baseline/profile/compare_operator_profiles.py \
  --model_path "$MODEL_PATH" \
  --run_name baseline_vs_hf_vs_vllm \
  --methods baseline_paged,hf_sdpa,vllm_eager \
  --warmup_prompts 1 \
  --profile_prompts 2 \
  --max_new_tokens 16 \
  --continue_on_error
```

`baseline/profile/` 下还包含：

- `bench_cornerparallel_vs_serial.py`
- `bench_stream_parallel.py`
- `profile_decode_step.py`
- `profile_operators.py`
- `compare_operator_profiles.py`

### 3.5 H100-4 离线生成

```bash
torchrun --nproc_per_node=1 \
  H100-4/scripts/offline_generate.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml \
  --prompt "请简要解释什么是分页注意力。" \
  --max_new_tokens 64
```

也可以从文件读 prompt：

```bash
torchrun --nproc_per_node=1 \
  H100-4/scripts/offline_generate.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml \
  --prompt_file baseline/prompts.jsonl \
  --max_new_tokens 64 \
  --output H100-4/results/offline_generate.json
```

### 3.6 H100-4 benchmark

```bash
torchrun --nproc_per_node=1 \
  H100-4/scripts/benchmark.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml \
  --prompt_file baseline/prompts.jsonl \
  --max_new_tokens 64 \
  --output H100-4/results/benchmark_local.json
```

### 3.7 H100-4 latency benchmark

```bash
torchrun --nproc_per_node=1 \
  H100-4/scripts/latency_benchmark.py \
  --config H100-4/configs/qwen2_1.5b_local.yaml \
  --output-json H100-4/results/latency_local.json
```

## 4. 已实现能力概览

### 4.1 Baseline

- 支持多种模型加载：HF 模型目录、HF 单文件 checkpoint、GGUF 文件/目录。
- 支持多种量化路径：`int8`、`int4`、`gptq`、`awq`。
- 支持 PagedAttention，自定义 KV block 管理。
- 支持 Triton decode kernel 与部分融合算子。
- 支持连续动态批处理、自动 batch size 估计、chunked prefill 相关实验代码。
- 支持 KV 压缩与 token cache。

### 4.2 H100-4

- 支持单机多卡分布式推理。
- 支持 Qwen dense 与 Qwen3.5 MoE 文本路径。
- 支持 Paged KV Cache。
- 支持连续 batching、mixed prefill/decode、prefill chunk。
- 支持 KV 压缩。
- 支持 HTTP 与 SSE 流式接口。
- 支持配置驱动启动与离线 benchmark。

## 5. 运行注意事项

- 所有命令都默认从仓库根目录 `sii_project/` 执行。
- `simple_dynamic_batch_benchmark.py` 当前只支持 HF 模型，不支持 GGUF。
- `H100-4/configs/*.yaml` 中的 `model.path` 需要按实际机器修改。
- `torchrun` 后面直接接脚本路径，不要额外写 `python`。
- 如果本机显存较小，优先减少 `--num_prompts`、`--max_new_tokens`、`--max_batch_size`，必要时换更小模型或量化模型。

## 6. 建议验收顺序

1. 先跑 `baseline/simple_dynamic_batch_benchmark.py` 的 smoke test。
2. 再跑 `baseline/baseline_inference.py`，确认文本输出正常。
3. 再跑 `baseline/benchmark.py`，确认能产出 JSON 结果。
4. 最后按配置启动 `H100-4/scripts/serve.py`，检查 `/healthz` 与 `/v1/generate`。
