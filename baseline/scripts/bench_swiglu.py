#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bench_swiglu.py
===============
对比 SwiGLU decode 阶段两种实现的性能：
  - triton: 自定义 Triton fused GEMV kernel (swiglu_fused_gemv)
  - torch:  F.linear + F.silu 调用 cuBLAS

用法：
  python bench_swiglu.py
  python bench_swiglu.py --hidden 4096 --intermediate 11008 --batch_sizes 1 4 8 16 32
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# 把项目根目录加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triton_kernel import swiglu_fused_gemv

WARMUP = 50
REPEAT = 200
DEVICE = "cuda"


def swiglu_torch(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    gate_bias: torch.Tensor | None,
    up_bias: torch.Tensor | None,
) -> torch.Tensor:
    """纯 PyTorch 实现：F.linear + F.silu"""
    gate = F.linear(x, gate_weight, gate_bias)
    up = F.linear(x, up_weight, up_bias)
    return F.silu(gate) * up


def bench(fn, *args, warmup=WARMUP, repeat=REPEAT):
    """CUDA event 计时，返回平均时间 (ms)"""
    # warmup
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def run(hidden: int, intermediate: int, batch_sizes: list[int], has_bias: bool):
    gate_w = torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
    up_w   = torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
    gate_b = torch.randn(intermediate, dtype=torch.float16, device=DEVICE) if has_bias else None
    up_b   = torch.randn(intermediate, dtype=torch.float16, device=DEVICE) if has_bias else None

    header = f"{'batch':>6}  {'triton(ms)':>12}  {'torch(ms)':>12}  {'speedup':>9}"
    print(f"\n  hidden={hidden}, intermediate={intermediate}, bias={has_bias}")
    print("  " + "-" * len(header))
    print("  " + header)
    print("  " + "-" * len(header))

    for B in batch_sizes:
        x = torch.randn(B, hidden, dtype=torch.float16, device=DEVICE)

        t_triton = bench(swiglu_fused_gemv, x, gate_w, up_w, gate_b, up_b)
        t_torch  = bench(swiglu_torch,      x, gate_w, up_w, gate_b, up_b)

        speedup = t_torch / t_triton
        flag = "  <<< triton wins" if speedup > 1.05 else ("  <<< torch wins" if speedup < 0.95 else "")
        print(f"  {B:>6}  {t_triton:>12.4f}  {t_torch:>12.4f}  {speedup:>9.3f}x{flag}")

    print()


def correctness_check(hidden=4096, intermediate=11008):
    """简单正确性验证"""
    B = 4
    gate_w = torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
    up_w   = torch.randn(intermediate, hidden, dtype=torch.float16, device=DEVICE)
    x      = torch.randn(B, hidden, dtype=torch.float16, device=DEVICE)

    out_triton = swiglu_fused_gemv(x, gate_w, up_w, None, None)
    out_torch  = swiglu_torch(x, gate_w, up_w, None, None)

    max_err = (out_triton - out_torch).abs().max().item()
    rel_err = ((out_triton - out_torch).abs() / (out_torch.abs() + 1e-5)).max().item()
    print(f"[Correctness] max_abs_err={max_err:.4e}  max_rel_err={rel_err:.4e}", end="")
    print("  OK" if max_err < 0.1 else "  WARN: large error!")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden",        type=int, default=4096)
    p.add_argument("--intermediate",  type=int, default=11008)
    p.add_argument("--batch_sizes",   type=int, nargs="+",
                   default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--no_bias", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("=" * 60)
    print("  SwiGLU decode: Triton fused GEMV  vs  torch F.linear")
    print("=" * 60)
    correctness_check(args.hidden, args.intermediate)
    run(args.hidden, args.intermediate, args.batch_sizes, has_bias=not args.no_bias)

    # 额外跑一组 Qwen2.5-7B 常见尺寸
    if args.hidden == 4096 and args.intermediate == 11008:
        run(hidden=3584, intermediate=18944, batch_sizes=args.batch_sizes, has_bias=False)
