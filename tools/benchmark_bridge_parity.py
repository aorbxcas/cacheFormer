#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""桥接一致性检查：Blender 导出的 H5 vs `scene_processor/to_h5.py` 的参考 H5。

检查分三层（由浅到深）：
  1. **结构**：三角形数、texture 通道、c2w/fov 形状；
  2. **几何/材质**：包围盒、法线集合、13 通道逐通道均值（能发现坐标系或色彩空间错位）；
  3. **渲染**：两边分别用 RenderFormer 出图，算 absL1 / PSNR（`--render`，需要权重）。

用法：
  python tools/benchmark_bridge_parity.py \
      --ref tmp/c1_scenes/cbox.h5 --bridge tmp/c1_scenes/cbox_bridge.h5
  python tools/benchmark_bridge_parity.py --ref ... --bridge ... --render --resolution 256
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.utils.metrics import abs_l1, psnr, rel_l1  # noqa: E402

CHANNELS = [
    "diff_r", "diff_g", "diff_b", "spec_r", "spec_g", "spec_b", "rough",
    "n_x", "n_y", "n_z", "irr_r", "irr_g", "irr_b",
]


def _load(path: str | Path) -> Dict[str, np.ndarray]:
    import h5py

    with h5py.File(path, "r") as f:
        return {k: np.array(f[k]) for k in ("triangles", "vn", "texture", "c2w", "fov")}


def _bbox(v: np.ndarray) -> np.ndarray:
    p = v.reshape(-1, 3)
    return np.stack([p.min(0), p.max(0)])


def structural(ref: Dict, brg: Dict) -> Dict[str, object]:
    out: Dict[str, object] = {
        "triangles": [int(ref["triangles"].shape[0]), int(brg["triangles"].shape[0])],
        "texture_shape": [list(ref["texture"].shape), list(brg["texture"].shape)],
        "bbox_ref": np.round(_bbox(ref["triangles"].astype(np.float32)), 4).tolist(),
        "bbox_bridge": np.round(_bbox(brg["triangles"].astype(np.float32)), 4).tolist(),
        "c2w_max_diff": float(np.abs(ref["c2w"] - brg["c2w"]).max()),
        "fov": [float(np.ravel(ref["fov"])[0]), float(np.ravel(brg["fov"])[0])],
    }
    out["bbox_match"] = bool(np.allclose(out["bbox_ref"], out["bbox_bridge"], atol=1e-3))
    out["tri_count_match"] = out["triangles"][0] == out["triangles"][1]
    return out


def material_stats(ref: Dict, brg: Dict) -> Dict[str, Dict[str, float]]:
    ta = ref["texture"].astype(np.float32)
    tb = brg["texture"].astype(np.float32)
    out = {}
    for i, name in enumerate(CHANNELS):
        out[name] = {
            "ref_mean": float(ta[:, i].mean()),
            "bridge_mean": float(tb[:, i].mean()),
            "ratio": float(tb[:, i].mean() / max(ta[:, i].mean(), 1e-8)),
        }
    return out


def normals_stats(ref: Dict, brg: Dict) -> Dict[str, float]:
    a, b = ref["vn"].astype(np.float32), brg["vn"].astype(np.float32)
    return {
        "mean_abs_diff": float(np.abs(a - b).mean()),
        "length_ref": float(np.linalg.norm(a, axis=-1).mean()),
        "length_bridge": float(np.linalg.norm(b, axis=-1).mean()),
    }


def render_pair(ref_path: Path, brg_path: Path, resolution: int, model_id: str) -> Dict[str, float]:
    """用 RF 各渲染一帧并比较（顺序无关的最终判据）。"""
    import torch

    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rf = RenderFormerRenderingPipeline.from_pretrained(model_id).to(device)
    outs = []
    for p in (ref_path, brg_path):
        data = add_batch_dim(load_h5_scene(str(p)), device)
        with torch.no_grad():
            img, _ = rf.render(
                triangles=data["triangles"], texture=data["texture"],
                mask=data["mask"], vn=data["vn"],
                c2w=data["c2w"], fov=data["fov"],
                resolution=resolution, torch_dtype=torch.float16,
                return_vi_cache_info=True,
            )
        outs.append(img.float())
    a, b = outs
    return {
        "abs_l1": float(abs_l1(b, a).mean()),
        "rel_l1": float(rel_l1(b, a).mean()),
        "psnr_std": float(psnr(b, a, data_range=1.0, peak_mode="std").mean()),
        "psnr_legacy": float(psnr(b, a, peak_mode="legacy").mean()),
        "mean_ref": float(a.mean()),
        "mean_bridge": float(b.mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="桥接一致性检查")
    ap.add_argument("--ref", type=str, required=True, help="to_h5 产出的参考 H5")
    ap.add_argument("--bridge", type=str, required=True, help="Blender 桥接导出的 H5")
    ap.add_argument("--render", action="store_true", help="额外做 RF 渲染对比（需权重与 GPU）")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    ref_p, brg_p = Path(args.ref), Path(args.bridge)
    ref, brg = _load(ref_p), _load(brg_p)
    report: Dict[str, object] = {
        "ref": str(ref_p),
        "bridge": str(brg_p),
        "structural": structural(ref, brg),
        "materials": material_stats(ref, brg),
        "normals": normals_stats(ref, brg),
    }

    s = report["structural"]
    print(f"[parity] 三角形 {s['triangles']}  bbox 一致={s['bbox_match']}  c2w 最大差={s['c2w_max_diff']:.4g}")
    print(f"[parity] fov {s['fov']}")
    print("\n| 通道 | 参考 | 桥接 | 比值 |")
    print("|---|---:|---:|---:|")
    for name, v in report["materials"].items():
        print(f"| {name} | {v['ref_mean']:.4f} | {v['bridge_mean']:.4f} | {v['ratio']:.3f} |")
    print(f"\n[parity] 法线：长度 ref={report['normals']['length_ref']:.4f} "
          f"brg={report['normals']['length_bridge']:.4f} 逐元素差={report['normals']['mean_abs_diff']:.4f}")

    if args.render:
        r = render_pair(ref_p, brg_p, args.resolution, args.model_id)
        report["render"] = r
        print(f"\n[parity] 渲染对比：absL1={r['abs_l1']:.5f}  relL1={r['rel_l1']:.4f}  "
              f"PSNR={r['psnr_std']:.2f} dB  (mean ref={r['mean_ref']:.4f} bridge={r['mean_bridge']:.4f})")

    out = Path(args.out) if args.out else brg_p.with_name(brg_p.stem + "_parity.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[parity] 写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
