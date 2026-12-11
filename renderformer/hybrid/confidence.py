# -*- coding: utf-8 -*-
"""置信度 α 的三种实现，统一接口 `ConfidenceField`。

对应论文 4.4.1 的"现状 → 方法"演进：
  1. `GlobalConfidence`  —— 一帧一个标量（最朴素的基線，等价 HybridProfile.fixed_alpha）
  2. `ConfidenceMap`     —— 现有启发式（梯度 + violation 加权 sigmoid，H3），**不是学习式**
  3. `SACFConfidence`    —— 学习式逐像素置信度场（见 hybrid/sacf.py）

三者都实现 `compute(hdr_neural, hdr_direct, depth, prev_alpha=None, *, features=None)
-> (alpha, info)`，其中 alpha 与 hdr_neural 同布局（BHWC 或 NCHW，末维 1 或 3）。

注意：论文 4.4.1 若写"现状是全局标量"，与代码不符——现状已经有逐像素启发式 α。
真正的对照应该是"全局标量 / 启发式 / 学习式"三方，见 tools/sacf_eval.py。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "ConfidenceField",
    "ConfidenceWeights",
    "ConfidenceMap",
    "GlobalConfidence",
    "TemporalConfidence",
    "make_confidence",
]


class ConfidenceField:
    """α 计算接口（鸭子类型 + 显式基类，便于 isinstance 检查）。"""

    name: str = "base"

    def compute(
        self,
        hdr_neural: torch.Tensor,
        hdr_direct: torch.Tensor,
        depth: torch.Tensor,
        prev_alpha: Optional[torch.Tensor] = None,
        *,
        features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:  # pragma: no cover - 接口
        raise NotImplementedError

    def to(self, device) -> "ConfidenceField":
        return self


# --------------------------------------------------------------------------- #
# 1) 全局标量
# --------------------------------------------------------------------------- #
class GlobalConfidence(ConfidenceField):
    """α 恒为标量。用于复现"全局信任旋钮"这一 baseline。"""

    name = "global"

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)

    def compute(self, hdr_neural, hdr_direct, depth, prev_alpha=None, *, features=None):
        alpha = torch.full_like(hdr_direct, self.alpha)
        return alpha, {"alpha_mean": self.alpha, "alpha_std": 0.0, "features_partial": 1.0}


# --------------------------------------------------------------------------- #
# 2) 启发式（原有实现，行为保持不变）
# --------------------------------------------------------------------------- #
@dataclass
class ConfidenceWeights:
    w0: float = 2.0
    w1: float = 4.0
    w2: float = 1.0
    w3: float = 2.0
    w4: float = 0.0


class ConfidenceMap(ConfidenceField):
    """H3：基于 violation + 深度边缘的 α 图（启发式，权重是常数，不训练）。"""

    name = "heuristic"

    def __init__(self, weights: ConfidenceWeights | None = None):
        self.weights = weights or ConfidenceWeights()

    def compute(
        self,
        hdr_neural: torch.Tensor,
        hdr_direct: torch.Tensor,
        depth: torch.Tensor,
        prev_alpha: torch.Tensor | None = None,
        *,
        features: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        violations = compute_violations(hdr_neural, hdr_direct)
        v_grad = _image_gradient_magnitude(hdr_neural.mean(dim=-1))
        v_edge = _image_gradient_magnitude(depth.squeeze(-1))

        v_grad_n = _normalize_violation(v_grad)
        v_edge_n = _normalize_violation(v_edge)
        v_energy_n = torch.full_like(v_grad_n, violations["viol_energy"])
        v_nonneg_n = torch.full_like(v_grad_n, violations["viol_nonneg"])

        w = self.weights
        score = (
            w.w0
            - w.w1 * v_energy_n
            - w.w2 * v_grad_n
            - w.w3 * v_edge_n
            - w.w4 * (prev_alpha if prev_alpha is not None else 0.0)
        )
        alpha = torch.sigmoid(score)
        if alpha.dim() == hdr_neural.dim() - 1:
            alpha = alpha.unsqueeze(-1)
        info = dict(violations)
        info["alpha_mean"] = float(alpha.mean())
        info["alpha_std"] = float(alpha.std()) if alpha.numel() > 1 else 0.0
        info["features_partial"] = 1.0
        return alpha, info


def compute_violations(
    hdr_neural: torch.Tensor,
    hdr_direct: torch.Tensor,
) -> Dict[str, float]:
    """标量违反率，用于日志与 α 的全局项。"""
    neg = (hdr_neural < 0).float().mean().item()
    indirect_raw = hdr_neural - hdr_direct
    energy = (indirect_raw < 0).float().mean().item()
    nonfinite = (~torch.isfinite(hdr_neural)).float().mean().item()
    return {
        "viol_nonneg": neg,
        "viol_energy": energy,
        "viol_nonfinite": nonfinite,
    }


def _image_gradient_magnitude(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 5:
        b, nv, h, w, _ = x.shape
        x = x.reshape(b * nv, h, w)
        out = _image_gradient_magnitude(x)
        return out.reshape(b, nv, h, w)
    if x.dim() == 4:
        b, nv, h, w = x.shape
        x = x.reshape(b * nv, h, w)
        out = _image_gradient_magnitude(x)
        return out.reshape(b, nv, h, w)
    x = x.unsqueeze(1)
    gx = F.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
    gy = F.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(gx * gx + gy * gy + 1e-8).squeeze(1)


def _normalize_violation(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1).float()
    lo = torch.quantile(flat, 0.05)
    hi = torch.quantile(flat, 0.95)
    return ((x.float() - lo) / (hi - lo + 1e-6)).clamp(0.0, 1.0).to(dtype=x.dtype)


# --------------------------------------------------------------------------- #
# 3) 时序平滑包装（把已有的 prev_alpha 真正用起来）
# --------------------------------------------------------------------------- #
class TemporalConfidence(ConfidenceField):
    """对任意 ConfidenceField 的输出做跨帧指数平滑：α_t = β·α_{t-1} + (1−β)·α_t。

    现有 `confidence.py` 早就接受 `prev_alpha`，但从未有调用方传入（死参数）。
    这里提供最小实现，Hybrid 管线在 `alpha_temporal_beta>0` 时自动套用。
    """

    def __init__(self, base: ConfidenceField, beta: float = 0.6):
        self.base = base
        self.beta = float(beta)
        self.name = f"temporal({base.name})"

    def to(self, device):
        self.base.to(device)
        return self

    def compute(self, hdr_neural, hdr_direct, depth, prev_alpha=None, *, features=None):
        alpha, info = self.base.compute(
            hdr_neural, hdr_direct, depth, prev_alpha, features=features
        )
        if prev_alpha is not None and self.beta > 0:
            prev = prev_alpha
            if prev.dim() != alpha.dim() and prev.dim() == alpha.dim() - 1:
                prev = prev.unsqueeze(-1)
            if prev.shape == alpha.shape:
                alpha = self.beta * prev + (1.0 - self.beta) * alpha
                info = dict(info)
                info["alpha_temporal"] = 1.0
        return alpha, info


def make_confidence(
    mode: str,
    *,
    alpha: float = 1.0,
    weights: Optional[ConfidenceWeights] = None,
    checkpoint: str | None = None,
    temporal_beta: float = 0.0,
    device=None,
) -> ConfidenceField:
    """按名字构造 α 实现：global | heuristic | sacf。"""
    mode = (mode or "heuristic").lower()
    if mode == "global":
        base: ConfidenceField = GlobalConfidence(alpha)
    elif mode == "heuristic":
        base = ConfidenceMap(weights)
    elif mode == "sacf":
        from renderformer.hybrid.sacf import SACFConfidence, load_sacf

        if checkpoint:
            base = load_sacf(checkpoint, device=device, temporal_beta=temporal_beta)
        else:
            base = SACFConfidence(temporal_beta=temporal_beta, device=device)
    else:
        raise ValueError(f"未知 alpha_mode: {mode}（可选 global|heuristic|sacf）")
    if temporal_beta > 0 and mode != "sacf":
        return TemporalConfidence(base, beta=temporal_beta)
    return base
