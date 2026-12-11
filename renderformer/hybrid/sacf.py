# -*- coding: utf-8 -*-
"""SACF：空间自适应置信度场（Spatially-Adaptive Confidence Field）。

对应论文 4.4 节。定位：
  - baseline-1：全局标量 α（`HybridProfile.fixed_alpha`）
  - baseline-2：现有启发式 α（`hybrid/confidence.py::ConfidenceMap`，梯度 + violation 加权 sigmoid）
  - 本模块：学习式 α_map，输入 GBuffer 代理特征，输出逐像素置信度

输入（11 通道，见 sacf_data.pack_features）：
    depth(1) | normal(3) | motion(2) | ∇L(2) | I_warp(3)
输出：
    α_map ∈ [0,1]，shape 与输入同布局（BHWC）。

设计约束（写进论文的"实现细节"）：
  1. 参数量 < 0.5 M，单帧 < 5 ms@256²（CPU 实测见 tools/sacf_eval.py --bench）；
  2. 推理时若缺 motion / normal，用零填充并在 meta 标注 `features_partial=True`；
  3. 与启发式 α 互补：SACF 主路，启发式可做兜底（`alpha_mode=heuristic` 即原行为）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from renderformer.hybrid.confidence import ConfidenceField

__all__ = ["SACFNet", "SACFConfidence", "load_sacf", "save_sacf", "sacf_losses", "count_params"]

IN_CHANNELS = 11


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _gn(channels: int) -> nn.Module:
    """GroupNorm，组数自适应通道数（保证整除）。"""
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)  # pragma: no cover


class _Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class _Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.net(torch.cat([x, skip], dim=1))


class SACFNet(nn.Module):
    """4 级 U-Net，输出 1 通道 logit。

    参数量：base=24 → 约 0.48 M；base=16 → 约 0.21 M。
    """

    def __init__(self, in_channels: int = IN_CHANNELS, base: int = 24):
        super().__init__()
        self.base = int(base)
        b = int(base)
        self.stem = _Down(in_channels, b)
        self.d1 = _Down(b, b * 2)
        self.d2 = _Down(b * 2, b * 4)
        self.d3 = _Down(b * 4, b * 4)
        self.u2 = _Up(b * 4, b * 4, b * 2)
        self.u1 = _Up(b * 2, b * 2, b)
        self.u0 = _Up(b, b, b)
        self.head = nn.Conv2d(b, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 2.0)  # 初始 α≈0.88，接近"信任"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,C,H,W] → logits [B,1,H,W]。"""
        s0 = self.stem(x)
        s1 = self.d1(F.avg_pool2d(s0, 2))
        s2 = self.d2(F.avg_pool2d(s1, 2))
        s3 = self.d3(F.avg_pool2d(s2, 2))
        y = self.u2(s3, s2)
        y = self.u1(y, s1)
        y = self.u0(y, s0)
        return self.head(y)


def _to_nchw(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """[B,N,H,W,C] → [B*N,C,H,W]，返回是否做了转换。"""
    if x.dim() == 5:
        b, n, h, w, c = x.shape
        return x.reshape(b * n, h, w, c).permute(0, 3, 1, 2).contiguous(), True
    return x, False


class SACFConfidence(ConfidenceField):
    """把 SACFNet 包装成与启发式 α 相同的接口。

    `compute()` 需要额外特征；若调用方只给了 (N, D, depth)，会退化为启发式 α 并在
    meta 里标 `features_partial=True`（保证 Hybrid 管线在没接 GBuffer 时不崩）。
    """

    def __init__(
        self,
        net: Optional[SACFNet] = None,
        *,
        temporal_beta: float = 0.0,
        fallback: Optional[ConfidenceField] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.net = (net or SACFNet()).to(dtype=dtype)
        if device is not None:
            self.net.to(device)
        self.net.eval()
        self.temporal_beta = float(temporal_beta)
        if fallback is None:
            from renderformer.hybrid.confidence import ConfidenceMap

            fallback = ConfidenceMap()
        self.fallback = fallback
        self.dtype = dtype
        self.last_features_partial = True

    @property
    def name(self) -> str:
        return "sacf"

    def to(self, device) -> "SACFConfidence":
        self.net.to(device)
        return self

    @torch.no_grad()
    def compute(
        self,
        hdr_neural: torch.Tensor,
        hdr_direct: torch.Tensor,
        depth: torch.Tensor,
        prev_alpha: Optional[torch.Tensor] = None,
        *,
        features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """返回 (α, info)；α 与 hdr_neural 同布局（BHWC 或 NCHW）。"""
        if features is None:
            alpha, info = self.fallback.compute(hdr_neural, hdr_direct, depth, prev_alpha)
            self.last_features_partial = True
            info = dict(info)
            info["features_partial"] = 1.0
            return alpha, info

        feats, bhwc = _to_nchw(features.to(dtype=self.dtype))
        if feats.shape[1] != IN_CHANNELS:
            raise ValueError(f"SACF 需要 {IN_CHANNELS} 通道特征，得到 {feats.shape[1]}")
        logits = self.net(feats)
        alpha = torch.sigmoid(logits)

        if prev_alpha is not None and self.temporal_beta > 0:
            prev, _ = _to_nchw(prev_alpha.to(dtype=alpha.dtype))
            if prev.shape[-2:] == alpha.shape[-2:]:
                beta = self.temporal_beta
                alpha = beta * prev + (1.0 - beta) * alpha

        info = {
            "alpha_mean": float(alpha.mean()),
            "alpha_std": float(alpha.std()) if alpha.numel() > 1 else 0.0,
            "features_partial": 0.0,
            "alpha_p10": float(torch.quantile(alpha.flatten(), 0.10)),
            "alpha_p90": float(torch.quantile(alpha.flatten(), 0.90)),
        }
        self.last_features_partial = False

        if bhwc:
            b, n, h, w, _ = hdr_neural.shape
            c = alpha.shape[1]
            if c == 1:
                alpha = alpha.permute(0, 2, 3, 1).reshape(b, n, h, w, 1)
            else:  # pragma: no cover - 未来 3 通道版本
                alpha = alpha.permute(0, 2, 3, 1).reshape(b, n, h, w, c)
            return alpha, info
        return alpha, info


def save_sacf(conf: SACFConfidence, path: str | Path, meta: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": conf.net.state_dict(),
            "net_kwargs": {
                "in_channels": IN_CHANNELS,
                "base": int(getattr(conf.net, "base", 24)),
            },
            "temporal_beta": conf.temporal_beta,
            "meta": meta or {},
        },
        path,
    )


def load_sacf(path: str | Path, device: Optional[torch.device] = None,
              temporal_beta: Optional[float] = None) -> SACFConfidence:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    net = SACFNet(**ckpt.get("net_kwargs", {}))
    net.load_state_dict(ckpt["state_dict"])
    beta = ckpt.get("temporal_beta", 0.0) if temporal_beta is None else temporal_beta
    conf = SACFConfidence(net=net, temporal_beta=float(beta), device=device)
    return conf


# --------------------------------------------------------------------------- #
# 损失
# --------------------------------------------------------------------------- #
def sacf_losses(
    alpha: torch.Tensor,
    fused: torch.Tensor,
    ref: torch.Tensor,
    i_warp: torch.Tensor,
    i_true: torch.Tensor,
    edge: Optional[torch.Tensor] = None,
    w_main: float = 1.0,
    w_conf: float = 0.5,
    w_sup: float = 0.5,
    w_smooth: float = 0.05,
    w_edge: float = 0.05,
    conf_tau: float = 2.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """四项损失（对应 4.4.3）。

    Args:
        alpha:   [B,1,H,W] 置信度
        fused:   [B,3,H,W] 合成结果 D + α⊙I_warp
        ref:     [B,3,H,W] 参照（RF 完整输出或 GT）
        i_warp:  [B,3,H,W] warp 来的间接光
        i_true:  [B,3,H,W] 真实间接光（warp 误差的来源）
        edge:    [B,1,H,W] stop_grad 的深度/法线边缘强度（0–1），越大越允许突变
        conf_tau: 误差归一的尺度倍数（相对全图平均误差）

    损失组成：
        main   = |D + α⊙I_warp − ref|         主损失（推动 α 在 warp 有用的地方变大）
        conf   = α·|I_warp − I_true|           置信度成本（惩罚"错误地信任"）
        sup    = |α − clip(1 − err/(τ·mean_err))|   置信度监督（给出明确目标，防塌陷）
        smooth = |∇α|                          平滑正则
        edge   = (1−edge)·|∇α|                 边缘保持（边缘处允许突变）
    """
    main = (fused - ref).abs().mean()

    err = (i_warp - i_true).abs().mean(dim=1, keepdim=True)  # [B,1,H,W]
    err_mean = err.detach().mean().clamp_min(1e-6)
    conf = (alpha * err.detach()).mean()
    target = (1.0 - err.detach() / (conf_tau * err_mean)).clamp(0.0, 1.0)
    sup = (alpha - target).abs().mean()

    gx = alpha[..., :, 1:] - alpha[..., :, :-1]
    gy = alpha[..., 1:, :] - alpha[..., :-1, :]
    smooth = gx.abs().mean() + gy.abs().mean()
    if edge is None:
        edge_loss = torch.zeros((), device=alpha.device, dtype=alpha.dtype)
    else:
        e = F.interpolate(edge, size=alpha.shape[-2:], mode="nearest")
        ex = e[..., :, 1:]
        ey = e[..., 1:, :]
        edge_loss = ((1.0 - ex) * gx.abs()).mean() + ((1.0 - ey) * gy.abs()).mean()

    total = (
        w_main * main
        + w_conf * conf
        + w_sup * sup
        + w_smooth * smooth
        + w_edge * edge_loss
    )
    return total, {
        "loss": float(total),
        "main": float(main),
        "conf": float(conf),
        "sup": float(sup),
        "smooth": float(smooth),
        "edge": float(edge_loss),
        "alpha_mean": float(alpha.mean()),
        "alpha_std": float(alpha.std()) if alpha.numel() > 1 else 0.0,
    }
