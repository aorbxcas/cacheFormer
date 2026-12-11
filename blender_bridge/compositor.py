# -*- coding: utf-8 -*-
"""合成器：线性空间 L = D + α·I，色调映射交给引擎（与论文 4.3.3 一致）。

为什么必须在线性空间合成：
  HDR 的 D 与 I 若各自 tonemap 后再相加，亮度关系被非线性压缩破坏，边缘会出现
  亮度错位；正确顺序是 线性相加 → 一次 tonemap。

本模块只做纯 numpy 运算，便于在 Blender 内（无 PIL/无 OpenCV）与离线脚本中共用。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

__all__ = ["compose", "tonemap_reinhard", "linear_to_srgb", "to_display", "save_png", "load_gbuffer"]


def compose(direct: np.ndarray, indirect: np.ndarray, alpha=1.0) -> np.ndarray:
    """L = D + α·I。alpha 可以是标量或 [H,W,1] 的逐像素置信度。"""
    d = np.asarray(direct, dtype=np.float32)
    i = np.asarray(indirect, dtype=np.float32)
    if d.shape[:2] != i.shape[:2]:
        raise ValueError(f"分辨率不一致: {d.shape} vs {i.shape}")
    if np.isscalar(alpha):
        a = np.float32(alpha)
    else:
        a = np.asarray(alpha, dtype=np.float32)
        if a.ndim == 2:
            a = a[..., None]
    return d + a * i


def tonemap_reinhard(x: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32) * float(exposure)
    return y / (1.0 + np.maximum(y, 0.0))


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    y = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def to_display(x: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """线性 HDR → 8bit sRGB（仅用于可视化/截图，不用于指标）。"""
    rgb = linear_to_srgb(tonemap_reinhard(x, exposure))[..., :3]
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_png(path: str | Path, rgba_or_rgb: np.ndarray) -> None:
    """用 Blender 的图像 API 存 PNG（无需 PIL）。"""
    import bpy

    arr = np.asarray(rgba_or_rgb)
    if arr.dtype != np.uint8:
        arr = to_display(arr)
    h, w = arr.shape[:2]
    if arr.shape[-1] == 3:
        arr = np.concatenate([arr, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = f"bridge_save_{path.stem}"
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    # Blender 像素自下而上
    flipped = np.ascontiguousarray(arr[::-1].astype(np.float32) / 255.0)
    img.pixels.foreach_set(flipped.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def load_gbuffer(gbuffer_dir: str | Path) -> Dict[str, np.ndarray]:
    """读取 `export_gbuffer` 产出的 npy 集合（缺哪个就少哪个）。"""
    d = Path(gbuffer_dir)
    out: Dict[str, np.ndarray] = {}
    for key, fname in (
        ("depth", "depth.npy"),
        ("depth_ray", "depth_ray.npy"),
        ("normal", "normal.npy"),
        ("albedo", "diffuse_color.npy"),
        ("direct", "direct.npy"),
        ("combined", "image.npy"),
    ):
        p = d / fname
        if p.is_file():
            out[key] = np.load(p)
    if "indirect" not in out and "combined" in out and "direct" in out:
        out["indirect"] = np.maximum(out["combined"] - out["direct"], 0.0)
    return out


def compose_from_gbuffer(
    gbuffer_dir: str | Path,
    alpha=1.0,
    exposure: float = 1.0,
    out_png: Optional[str | Path] = None,
) -> np.ndarray:
    """一步到位：读 GBuffer → 分解 indirect → 合成 → 可选存 PNG。"""
    gb = load_gbuffer(gbuffer_dir)
    if "direct" not in gb or "indirect" not in gb:
        raise KeyError("GBuffer 里缺少 Direct/Indirect（先跑 export_gbuffer）")
    fused = compose(gb["direct"][..., :3], gb["indirect"][..., :3], alpha)
    if out_png:
        save_png(out_png, fused)
    return fused
