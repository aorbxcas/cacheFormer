# -*- coding: utf-8 -*-
"""Cycles 真值（gt_cache/cycles）读取、曝光标定与 GT 参照指标。

现状问题（见 docs/指标与计时协议.md）：
  离线 GT 是 `tools/c1_render_cycles_gt.py` 用 `--emission_scale` 硬凑出来的，
  manifest 里残留 `gt_to_neural_scale ≈ 960–1220`，量级差 10³。直接算 absL1/PSNR
  没有意义，必须先做一次**单参数曝光/强度标定**：
      s* = argmin_s || s·pred − gt ||²  ⇒  s* = <pred, gt> / <pred, pred>
  标定结果落在整幅图上（场景级），逐场景缓存到 `gt_cache/calibration.json`。

注意：标定只吸收"全局线性缩放"，不能修正色彩管理 / 非线性 tonemap 差异。
因此报告里同时给 `raw`（未标定）与 `calibrated` 两列，正文只用 calibrated 并注明。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from renderformer.utils.metrics import abs_l1, psnr, rel_l1, ssim, summarize

__all__ = [
    "gt_path",
    "meta_path",
    "list_gt_views",
    "load_gt",
    "load_meta",
    "fit_scale",
    "Calibration",
    "load_calibration",
    "save_calibration",
    "compare_to_gt",
]

DEFAULT_GT_ROOT = Path("gt_cache/cycles")
DEFAULT_CALIB = Path("gt_cache/calibration.json")


def gt_path(gt_root: str | Path, scene: str, resolution: int, view_id: int) -> Path:
    return Path(gt_root) / scene / str(resolution) / f"{view_id:04d}_gt_full.exr"


def meta_path(gt_root: str | Path, scene: str, resolution: int, view_id: int) -> Path:
    return Path(gt_root) / scene / str(resolution) / f"{view_id:04d}_meta.json"


def list_gt_views(gt_root: str | Path, scene: str, resolution: int) -> list[int]:
    d = Path(gt_root) / scene / str(resolution)
    if not d.is_dir():
        return []
    ids = sorted(
        int(p.name.split("_")[0])
        for p in d.glob("*_gt_full.exr")
        if p.name.split("_")[0].isdigit()
    )
    return ids


def load_gt(
    gt_root: str | Path, scene: str, resolution: int, view_id: int
) -> Optional[np.ndarray]:
    """读 HDR GT，返回 [H,W,3] float32；文件或解码器缺失时返回 None。"""
    p = gt_path(gt_root, scene, resolution, view_id)
    if not p.is_file():
        return None
    try:
        import imageio.v3 as iio
    except ImportError:  # pragma: no cover
        return None
    arr = iio.imread(p)
    if arr.ndim == 2:  # 单通道兼容
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return arr[..., :3].astype(np.float32)


def load_meta(
    gt_root: str | Path, scene: str, resolution: int, view_id: int
) -> Optional[dict]:
    p = meta_path(gt_root, scene, resolution, view_id)
    if not p.is_file():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def fit_scale(pred: np.ndarray | torch.Tensor, gt: np.ndarray | torch.Tensor) -> Dict[str, float]:
    """最小二乘求单一线性缩放 s（pred→gt），并给拟合质量。

    只在 gt 非零像素上统计，避免背景主导；同时返回中位数比值做鲁棒性参照。
    """
    a = torch.as_tensor(pred, dtype=torch.float64).flatten()
    b = torch.as_tensor(gt, dtype=torch.float64).flatten()
    if a.numel() != b.numel():
        raise ValueError(f"尺寸不一致: {a.numel()} vs {b.numel()}")
    m = torch.isfinite(a) & torch.isfinite(b) & (b > 1e-6)
    if m.sum() == 0:
        return {"scale": float("nan"), "scale_median": float("nan"), "r2": float("nan"), "n": 0.0}
    aa, bb = a[m], b[m]
    denom = (aa * aa).sum().clamp_min(1e-12)
    s = (aa * bb).sum() / denom
    resid = (s * aa - bb).pow(2)
    var = (bb - bb.mean()).pow(2).sum().clamp_min(1e-12)
    r2 = 1.0 - resid.sum() / var
    ratio = (bb / aa.clamp_min(1e-12)).median()
    return {
        "scale": float(s),
        "scale_median": float(ratio),
        "r2": float(r2),
        "n": float(m.sum()),
    }


class Calibration:
    """场景级曝光标定缓存：{"scenes": {scene: {"scale": ..., "r2": ..., "n": ...}}}"""

    def __init__(self, path: str | Path = DEFAULT_CALIB):
        self.path = Path(path)
        self.data: Dict[str, dict] = {}
        if self.path.is_file():
            with open(self.path, "r", encoding="utf-8") as f:
                self.data = json.load(f).get("scenes", {})

    def get(self, scene: str) -> Optional[float]:
        entry = self.data.get(scene)
        if not entry:
            return None
        s = entry.get("scale")
        return float(s) if s is not None else None

    def update(self, scene: str, info: Dict[str, float]) -> None:
        self.data[scene] = {k: float(v) for k, v in info.items() if v is not None}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "scenes": self.data}, f, indent=2, ensure_ascii=False)

    def to_dict(self) -> Dict[str, dict]:
        return dict(self.data)


def load_calibration(path: str | Path = DEFAULT_CALIB) -> Calibration:
    return Calibration(path)


def save_calibration(cal: Calibration, path: str | Path = DEFAULT_CALIB) -> None:
    cal.path = Path(path)
    cal.save()


def compare_to_gt(
    pred: np.ndarray | torch.Tensor,
    gt: np.ndarray | torch.Tensor,
    scale: float | None = None,
    data_range: float | None = None,
) -> Dict[str, float]:
    """GT 参照指标。

    Args:
        scale: 曝光/强度标定系数；None 表示用 raw（未标定）。
        data_range: PSNR 动态范围；None 时用标定后 GT 的 99.5 分位（HDR 惯例，需在正文注明）。
    返回可读的扁平字典，便于直接写 CSV。
    """
    p = torch.as_tensor(pred, dtype=torch.float32)
    g = torch.as_tensor(gt, dtype=torch.float32)
    tag = "cal" if scale is not None else "raw"
    if scale is not None:
        p = p * float(scale)
    dr = data_range
    if dr is None:
        dr = float(torch.quantile(g.flatten(), 0.995).clamp_min(1e-6))
    out = {
        f"absL1_{tag}": float(abs_l1(p, g).mean()),
        f"relL1_{tag}": float(rel_l1(p, g).mean()),
        f"psnr_{tag}": float(psnr(p, g, data_range=dr, peak_mode="std").mean()),
        "psnr_data_range": float(dr),
    }
    # SSIM 需要落在 [0,1]，先做与 PSNR 同口径的归一化
    pn = (p / dr).clamp(0, 1)
    gn = (g / dr).clamp(0, 1)
    out[f"ssim_{tag}"] = float(ssim(pn, gn, data_range=1.0).mean())
    return out


def summarize_gt_series(rows: list[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """把逐帧 compare_to_gt 结果聚合成 mean/median/p95。"""
    if not rows:
        return {}
    keys = [k for k in rows[0] if not k.startswith("psnr_data_range")]
    return {k: summarize([r[k] for r in rows]) for k in keys}
