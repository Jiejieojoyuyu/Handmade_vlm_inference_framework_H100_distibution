#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全局超参与运行时常量。"""

import torch

DEVICE         = "cuda:0"
DTYPE          = torch.float16
MAX_NEW_TOKENS = 256
BLOCK_SIZE     = 16      # 每个 KV 块容纳的 token 数
NUM_BLOCKS     = 4096    # 总物理块数
SEED           = 42

# ── KV Cache 压缩（StreamingLLM + H2O + SnapKV 混合策略）─────────────────────
# 仅对非量化模型生效；量化推理路径不受影响。
KV_COMPRESS_ENABLE = False   # 是否启用 KV cache 压缩
KV_MAX_LEN         = 512     # prefill 长度超过此值时触发压缩（token 数）
KV_BUDGET          = 256     # 压缩后每条序列保留的 token 数
KV_SINK_SIZE       = 4       # 始终保留的前缀 token 数（attention sink）
KV_RECENT_SIZE     = 32      # 始终保留的最近 token 数（+ 作为评分窗口）

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
