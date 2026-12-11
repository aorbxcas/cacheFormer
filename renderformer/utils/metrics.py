# -*- coding: utf-8 -*-
"""统一图像 / 序列指标（无第三方依赖，只依赖 torch）。

设计要点（对应 docs/指标与计时协议.md）：
  - 输入布局自适应：接受 [..., H, W, C]（BHWC / BNHWC）或 [..., C, H, W]；
  - 每个函数返回逐图标量，形状 [B]，由上层再做帧间聚合（mean / median / p95）；
  - PSNR 提供两种口径：
      peak_mode="std"    —— 标准口径，data_range 由调用方给（LDR=1.0）；
      peak_mode="legacy" —— 历史口径，peak = 参考图 99 分位（与旧脚本一致，仅用于对照）；
  - 时序指标 tLP / flicker 用来回答「复用是否闪烁」，这是时域复用论文的必备项。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "to_bchw",
    "abs_l1",
    "rel_l1",
    "psnr",
    "ssim",
    "temporal_l1",
    "flicker_energy",
    "MetricAccumulator",
    "summarize",
]


# --------------------------------------------------------------------------- #
# 布局转换
# --------------------------------------------------------------------------- #
def to_bchw(x: torch.Tensor) -> torch.Tensor:
    """把 [...,H,W,C] 或 [...,C,H,W] 统一成 [B,C,H,W]。"""
    if x.dim() < 3:
        raise ValueError(f"期望至少 3 维，得到 {tuple(x.shape)}")
    if x.shape[-1] in (1, 3, 4):
        # channel-last：把最后两个前维拍平
        b = 1
        for s in x.shape[:-3]:
            b *= int(s)
        h, w, c = x.shape[-3], x.shape[-2], x.shape[-1]
        return x.reshape(b, h, w, c).permute(0, 3, 1, 2).contiguous()
    b = 1
    for s in x.shape[:-3]:
        b *= int(s)
    c, h, w = x.shape[-3], x.shape[-2], x.shape[-1]
    return x.reshape(b, c, h, w).contiguous()


def _pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = to_bchw(a).float(), to_bchw(b).float()
    if a.shape != b.shape:
        raise ValueError(f"形状不一致: {tuple(a.shape)} vs {tuple(b.shape)}")
    return a, b


# --------------------------------------------------------------------------- #
# 逐图误差
# --------------------------------------------------------------------------- #
def abs_l1(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """逐图平均绝对误差（HDR 线性域）。返回 [B]。"""
    a, b = _pair(pred, ref)
    return (a - b).abs().flatten(1).mean(dim=1)


def rel_l1(pred: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """逐图相对 L1：sum|a-b| / (sum|b| + eps)。避免亮区主导评分。"""
    a, b = _pair(pred, ref)
    num = (a - b).abs().flatten(1).sum(dim=1)
    den = b.abs().flatten(1).sum(dim=1).clamp_min(eps)
    return num / den


def psnr(
    pred: torch.Tensor,
    ref: torch.Tensor,
    data_range: float | None = None,
    peak_mode: str = "std",
) -> torch.Tensor:
    """逐图 PSNR。

    Args:
        data_range: peak_mode="std" 时的动态范围（LDR 通常 1.0）。
        peak_mode:
            "std"    —— 标准口径，peak = data_range（必须给）；
            "legacy" —— 历史口径，peak = 参考图 99 分位（旧脚本行为，仅对照用）。
    返回 [B]；完全一致时返回 +inf（用 torch.inf，便于上层过滤）。
    """
    a, b = _pair(pred, ref)
    b2 = b.flatten(1)
    if peak_mode == "legacy":
        peak = torch.quantile(b2, 0.99, dim=1).clamp_min(1e-8)
    elif peak_mode == "std":
        if data_range is None:
            raise ValueError('peak_mode="std" 需要显式给出 data_range')
        peak = torch.full((b2.shape[0],), float(data_range), device=b2.device)
    else:
        raise ValueError(f"未知 peak_mode: {peak_mode}")
    mse = (a - b).pow(2).flatten(1).mean(dim=1).clamp_min(1e-20)
    out = 10.0 * torch.log10(peak.pow(2) / mse)
    identical = (a - b).abs().flatten(1).max(dim=1).values <= 1e-12
    return torch.where(identical, torch.full_like(out, float("inf")), out)


def _gaussian_window(win: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(win, device=device, dtype=dtype) - (win - 1) / 2.0
    g = torch.exp(-(coords.pow(2)) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return g  # 1D


def ssim(
    pred: torch.Tensor,
    ref: torch.Tensor,
    data_range: float = 1.0,
    win: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """逐图 SSIM（高斯窗，逐通道平均后取均值）。返回 [B]。

    对 HDR 图像应先把两图按同一曝光压到 [0,data_range] 再调用，否则 C1/C2 无意义。
    """
    a, b = _pair(pred, ref)
    b_, c, h, w = a.shape
    if min(h, w) < win:
        win = max(3, min(h, w) // 2 * 2 + 1)
    g = _gaussian_window(win, sigma, a.device, a.dtype)
    ker = (g[:, None] * g[None, :]).expand(c, 1, win, win).contiguous()
    pad = win // 2

    def filt(x):
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), ker, groups=c)

    mu_a, mu_b = filt(a), filt(b)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sa = filt(a * a) - mu_a2
    sb = filt(b * b) - mu_b2
    sab = filt(a * b) - mu_ab
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * mu_ab + c1) * (2 * sab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sa + sb + c2)
    return (num / den.clamp_min(1e-12)).flatten(1).mean(dim=1)


# --------------------------------------------------------------------------- #
# 时序指标
# --------------------------------------------------------------------------- #
def temporal_l1(frames: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """tLP：相邻帧 L1 差分的序列（长度 T-1）。

    用于衡量「复用帧与刷新帧之间是否跳变」；数值越小越稳定。
    """
    if isinstance(frames, torch.Tensor):
        seq = [frames[i] for i in range(frames.shape[0])]
    else:
        seq = list(frames)
    if len(seq) < 2:
        return torch.zeros(0)
    diffs = []
    for i in range(1, len(seq)):
        diffs.append(abs_l1(seq[i], seq[i - 1]))
    return torch.stack([d.mean() for d in diffs])


def flicker_energy(frames: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """闪烁能量：二阶差分（加速度）的均值，只对静态序列有意义。"""
    if isinstance(frames, torch.Tensor):
        seq = [frames[i] for i in range(frames.shape[0])]
    else:
        seq = list(frames)
    if len(seq) < 3:
        return torch.tensor(0.0)
    acc = []
    for i in range(2, len(seq)):
        second = seq[i] - 2.0 * seq[i - 1] + seq[i - 2]
        acc.append(second.abs().mean())
    return torch.stack(acc).mean()


# --------------------------------------------------------------------------- #
# 聚合
# --------------------------------------------------------------------------- #
def summarize(values: Iterable[float] | torch.Tensor) -> Dict[str, float]:
    """mean / std / median / p95 / min / max / n，NaN 与 inf 会被单独计数。"""
    t = torch.as_tensor(list(values) if not isinstance(values, torch.Tensor) else values).float()
    t = t.flatten()
    finite = t[torch.isfinite(t)]
    out = {
        "n": float(t.numel()),
        "n_nonfinite": float(t.numel() - finite.numel()),
    }
    if finite.numel() == 0:
        out.update({k: float("nan") for k in ("mean", "std", "median", "p95", "min", "max")})
        return out
    out.update(
        mean=finite.mean().item(),
        std=finite.std(unbiased=False).item() if finite.numel() > 1 else 0.0,
        median=finite.median().item(),
        p95=torch.quantile(finite, 0.95).item(),
        min=finite.min().item(),
        max=finite.max().item(),
    )
    return out


class MetricAccumulator:
    """把逐帧标量收进来，最后给 mean/median/p95 与「非有限值占比」。

    用法：
        acc = MetricAccumulator()
        acc.add("abs_l1", abs_l1(pred, ref))
        acc.add("psnr_std", psnr(pred, ref, data_range=1.0))
        acc.summary()   # {"abs_l1": {...}, "psnr_std": {...}}
    """

    def __init__(self):
        self._data: Dict[str, List[torch.Tensor]] = {}

    def add(self, name: str, values: torch.Tensor | float | Sequence[float]) -> None:
        if isinstance(values, (int, float)):
            v = torch.tensor([float(values)])
        elif isinstance(values, torch.Tensor):
            v = values.detach().float().flatten()
        else:
            v = torch.tensor([float(x) for x in values])
        self._data.setdefault(name, []).append(v)

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            k: summarize(torch.cat(v) if v else torch.zeros(0))
            for k, v in self._data.items()
        }

    def to_dict(self) -> Dict[str, float]:
        """扁平化，便于写 CSV。"""
        flat: Dict[str, float] = {}
        for name, stat in self.summary().items():
            for k, v in stat.items():
                flat[f"{name}_{k}"] = v
        return flat
