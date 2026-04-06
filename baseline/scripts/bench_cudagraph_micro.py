#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_cudagraph_micro.py
========================
不依赖真实模型，用 mock 前向来精确测量 CUDA graph 消除 CPU launch overhead 的收益。

测量对象：
  - baseline: 每步调用 mock_forward()（模拟数百个 CUDA kernel launch）
  - cuda_graph: 录制后 replay（仅 1 次 API 调用）

用法：
  cd /root/code/sii_project/baseline
  python3 scripts/bench_cudagraph_micro.py
"""

import sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEVICE = "cuda"
WARMUP = 10
REPEAT = 200

# ── 模拟 decode forward：线性层 + attention + FFN ────────────────────────────
def make_mock_forward(
    hidden: int = 4096,
    intermediate: int = 11008,
    num_heads: int = 32,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    num_layers: int = 28,
    bsz: int = 1,
    num_blocks: int = 512,
    block_size: int = 16,
):
    """构造一个模拟 decode forward（模拟真实模型的 kernel 数量与类型）"""
    from triton_kernel import decode_kv_scatter, paged_attn_decode

    # 权重（不需要是真实值，只需 shape 正确）
    weights = {
        "qkv": [torch.randn(num_heads * head_dim + 2 * num_kv_heads * head_dim, hidden,
                            dtype=torch.float16, device=DEVICE) for _ in range(num_layers)],
        "o":   [torch.randn(hidden, num_heads * head_dim,
                            dtype=torch.float16, device=DEVICE) for _ in range(num_layers)],
        "gate":[torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
                for _ in range(num_layers)],
        "up":  [torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
                for _ in range(num_layers)],
        "down":[torch.randn(hidden, intermediate, dtype=torch.float16, device=DEVICE)
                for _ in range(num_layers)],
    }
    cache = torch.zeros(num_layers, num_blocks, 2, num_kv_heads, block_size, head_dim,
                        dtype=torch.float16, device=DEVICE)
    block_table = torch.zeros(bsz, 16, dtype=torch.int32, device=DEVICE)
    for b in range(bsz):
        for i in range(16):
            block_table[b, i] = b * 16 + i
    seq_lens = torch.ones(bsz, dtype=torch.int32, device=DEVICE) * 32

    def forward(x):
        # x: [bsz, 1, hidden]
        import torch.nn.functional as F
        hidden_states = x
        arange_b = torch.arange(bsz, dtype=torch.long, device=DEVICE)
        for layer_i in range(num_layers):
            bsz_, _, h = hidden_states.shape
            # QKV projection
            qkv = F.linear(hidden_states.view(bsz_, h),
                           weights["qkv"][layer_i])
            q_size = num_heads * head_dim
            kv_size = num_kv_heads * head_dim
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = q.view(bsz_, num_heads, head_dim)
            k = k.view(bsz_, num_kv_heads, head_dim)
            v = v.view(bsz_, num_kv_heads, head_dim)

            # KV scatter
            write_pos = (seq_lens - 1).long()
            blk_idx = write_pos // block_size
            blk_off = (write_pos % block_size).to(torch.int32)
            phys    = block_table[arange_b, blk_idx].to(torch.int32)
            decode_kv_scatter(k.contiguous(), v.contiguous(),
                              cache[layer_i], phys, blk_off)

            # Paged attention decode
            out_attn = paged_attn_decode(q, cache[layer_i], block_table, seq_lens)
            # O proj
            hidden_states = F.linear(out_attn.view(bsz_, num_heads * head_dim),
                                     weights["o"][layer_i]).unsqueeze(1)
            # FFN (SwiGLU style, no activation for simplicity → just matmuls)
            gate = F.linear(hidden_states.view(bsz_, h), weights["gate"][layer_i])
            up   = F.linear(hidden_states.view(bsz_, h), weights["up"][layer_i])
            mid  = torch.nn.functional.silu(gate) * up
            hidden_states = F.linear(mid, weights["down"][layer_i]).unsqueeze(1)

        return hidden_states

    return forward, seq_lens


def bench_ms(fn, *args, warmup=WARMUP, repeat=REPEAT):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def run_bench(bsz=1, num_layers=28, hidden=4096, intermediate=11008,
              num_heads=32, num_kv_heads=4, head_dim=128):
    print(f"\n  layers={num_layers}, hidden={hidden}, bsz={bsz}")
    print(f"  {'─'*55}")

    forward, seq_lens = make_mock_forward(
        hidden=hidden, intermediate=intermediate,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
        num_layers=num_layers, bsz=bsz,
    )
    x = torch.randn(bsz, 1, hidden, dtype=torch.float16, device=DEVICE)

    # ── baseline ──
    t_base = bench_ms(forward, x)

    # ── CUDA graph ──
    g_x = x.clone()
    graph = torch.cuda.CUDAGraph()
    # warmup
    for _ in range(3):
        forward(g_x)
        seq_lens.add_(1)
    seq_lens.fill_(32)
    torch.cuda.synchronize()
    # capture
    with torch.cuda.graph(graph):
        g_out = forward(g_x)
    seq_lens.fill_(32)
    torch.cuda.synchronize()

    def graph_step(inp):
        g_x.copy_(inp)
        graph.replay()
        return g_out

    t_graph = bench_ms(graph_step, x)

    speedup = t_base / t_graph
    print(f"  {'baseline':<18s}: {t_base:8.4f} ms/step")
    print(f"  {'CUDA graph':<18s}: {t_graph:8.4f} ms/step")
    print(f"  speedup         : {speedup:.3f}x")


def bench_launch_overhead(num_layers=28, hidden=4096, bsz=1):
    """
    用微小矩阵量化纯 kernel launch overhead：
    矩阵很小，GPU 几乎是空闲的，CPU launch overhead 占主导。
    """
    import torch.nn.functional as F
    tiny_w = [torch.randn(hidden, hidden, dtype=torch.float16, device=DEVICE)
              for _ in range(num_layers * 5)]
    x = torch.randn(bsz, hidden, dtype=torch.float16, device=DEVICE)

    def many_launches(inp):
        h = inp
        for i in range(num_layers * 5):
            h = F.linear(h, tiny_w[i])   # square [hidden, hidden] × [bsz, hidden]
        return h

    t_base  = bench_ms(many_launches, x)
    g_x = x.clone()
    g = torch.cuda.CUDAGraph()
    for _ in range(3): many_launches(g_x)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        g_out = many_launches(g_x)

    def graph_step(inp):
        g_x.copy_(inp); g.replay(); return g_out

    t_graph = bench_ms(graph_step, x)
    kernels = num_layers * 5
    print(f"\n  纯 launch overhead 测试（{kernels} 次 F.linear，tiny matmul）")
    print(f"  {'─'*48}")
    print(f"  baseline  : {t_base:8.4f} ms   ({t_base/kernels*1000:.1f} μs/kernel)")
    print(f"  CUDA graph: {t_graph:8.4f} ms")
    print(f"  speedup   : {t_base/t_graph:.3f}x")


if __name__ == "__main__":
    print("=" * 60)
    print("  Decode step: baseline  vs  CUDA graph")
    print("=" * 60)

    # 小模型：GPU time 短，CPU launch overhead 占比高 → 体现 graph 收益
    run_bench(bsz=1, num_layers=8, hidden=512, intermediate=1024,
              num_heads=8, num_kv_heads=2, head_dim=64)

    run_bench(bsz=4, num_layers=8, hidden=512, intermediate=1024,
              num_heads=8, num_kv_heads=2, head_dim=64)

    # 纯 launch overhead 量化
    bench_launch_overhead(num_layers=28, hidden=512, bsz=1)
