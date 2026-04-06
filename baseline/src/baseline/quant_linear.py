#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QuantLinearGPTQ：持有 GPTQ packed 格式权重的线性层，支持 bits=4 和 bits=8。

权重张量（保持量化格式，不反量化存储）：
  qweight : [K//PACK, N]    int32   (PACK = 32//bits；沿 K 方向打包)
  scales  : [G, N]          fp16    (G = K // group_size)
  qzeros  : [G, N//PACK]    int32   (非对称时；对称量化时为 None)
  g_idx   : [K]             int32   (act-order 时；通常为 None)

forward 路径：
  M ≤ _GEMM_THRESHOLD 且无 g_idx  →  Triton WNA16 GEMV（decode 热路径）
  否则                              →  dequantize_wna16 + torch.mm（prefill）
"""

import torch
import torch.nn as nn

from .triton_kernel import dequantize_wna16, wna16_gemv

# decode / prefill 切换阈值（序列数 × token 数；可按 GPU 实测调整）
_GEMM_THRESHOLD = 8


class _WeightShapeProxy:
    """
    供 attention.py 等外部代码做形状检查（attn.q_proj.weight.shape[0]）。
    不实际持有 fp16 权重张量，避免不必要的显存分配。
    """
    __slots__ = ("shape",)

    def __init__(self, out_features: int, in_features: int):
        self.shape = (out_features, in_features)


class QuantLinearGPTQ(nn.Module):
    """
    WNA16 量化线性层，支持 bits=4（int4）和 bits=8（int8）。

    参数
    ----
    in_features, out_features : 与原 nn.Linear 对应
    bias          : [out_features] fp16 或 None
    qweight       : [K//PACK, N]   int32  (PACK = 32//bits)
    scales        : [G, N]         fp16
    qzeros        : [G, N//PACK]   int32  或 None
    g_idx         : [K]            int32  或 None（有则强制走 prefill 路径）
    group_size    : 量化 group 大小（通常 128）
    sym           : True = 对称量化
    bits          : 量化位宽（4 或 8）
    """

    def __init__(
        self,
        in_features:  int,
        out_features: int,
        bias:         torch.Tensor | None,
        qweight:      torch.Tensor,
        scales:       torch.Tensor,
        qzeros:       torch.Tensor | None,
        g_idx:        torch.Tensor | None,
        group_size:   int,
        sym:          bool,
        bits:         int = 4,
    ):
        super().__init__()
        assert bits in (4, 8), f"QuantLinearGPTQ 仅支持 bits=4 或 bits=8，收到 bits={bits}"

        self.in_features  = in_features
        self.out_features = out_features
        self.group_size   = group_size
        self.sym          = sym
        self.bits         = bits

        # 量化权重存为 buffer（随 .to(device) 自动迁移，不参与梯度）
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("scales",  scales.contiguous())

        if qzeros is not None:
            self.register_buffer("qzeros", qzeros.contiguous())
        else:
            self.qzeros: torch.Tensor | None = None

        if g_idx is not None:
            self.register_buffer("g_idx", g_idx.contiguous())
        else:
            self.g_idx: torch.Tensor | None = None

        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias: torch.Tensor | None = None

    # ------------------------------------------------------------------
    # 供 attention.py 等框架代码做形状探测（.weight.shape[0]）
    # ------------------------------------------------------------------
    @property
    def weight(self) -> _WeightShapeProxy:
        return _WeightShapeProxy(self.out_features, self.in_features)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : [..., in_features] fp16
        返回: [..., out_features] fp16
        """
        orig_shape = x.shape
        x_2d = x.view(-1, self.in_features)   # [M, K]
        M    = x_2d.shape[0]

        use_gemv = (M <= _GEMM_THRESHOLD) and (self.g_idx is None)

        if use_gemv:
            # ── decode 热路径：Triton WNA16 GEMV ─────────────────────────
            out = wna16_gemv(
                x_2d,
                self.qweight,
                self.scales,
                self.qzeros,
                self.group_size,
                self.sym,
                self.bits,
            )   # [M, N]
        else:
            # ── prefill / act-order 路径：on-the-fly dequant + torch.mm ─
            if self.g_idx is not None:
                w_fp16 = self._dequant_with_g_idx()
            else:
                w_fp16 = dequantize_wna16(
                    self.qweight,
                    self.scales,
                    self.qzeros,
                    self.group_size,
                    self.sym,
                    self.bits,
                )   # [K, N]
            out = torch.mm(x_2d, w_fp16)   # [M, N]

        if self.bias is not None:
            out = out + self.bias

        return out.view(*orig_shape[:-1], self.out_features)

    # ------------------------------------------------------------------
    # act-order（g_idx）dequant：在 CPU 上完成，适用于稀少的 act-order 模型
    # ------------------------------------------------------------------
    def _dequant_with_g_idx(self) -> torch.Tensor:
        """g_idx 存在时的 fallback dequant（CPU，仅在 prefill 调用）。"""
        bits       = self.bits
        pack_factor = 32 // bits
        mask        = (1 << bits) - 1

        K = self.in_features
        N = self.out_features

        qw = self.qweight.cpu().to(torch.int32)   # [K//8, N]
        sc = self.scales.cpu().float()             # [G, N]
        gi = self.g_idx.cpu().to(torch.long)       # [K]

        # 解包 qweight → [K, N] unsigned int32
        w_uint = torch.zeros(K, N, dtype=torch.int32)
        for i in range(pack_factor):
            w_uint[i::pack_factor, :] = (qw >> (bits * i)) & mask

        if self.qzeros is not None:
            qz    = self.qzeros.cpu().to(torch.int32)
            z_int = torch.zeros(sc.shape[0], N, dtype=torch.int32)
            for i in range(pack_factor):
                z_int[:, i::pack_factor] = (qz >> (bits * i)) & mask
            zero = z_int[gi].float() + 1.0   # [K, N]
        else:
            zero = torch.zeros(K, N)
        scales_exp = sc[gi].float()
        w_fp = (w_uint.float() - zero) * scales_exp

        return w_fp.to(self.scales.dtype).to(self.qweight.device)

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, sym={self.sym}"
        )


# 向后兼容别名
QuantLinear4bit = QuantLinearGPTQ
