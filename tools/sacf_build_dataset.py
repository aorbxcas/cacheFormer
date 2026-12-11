#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构造 SACF 训练/评测样本（无 Blender 版）。

每个样本（一帧）包含：
    features [11,H,W]   GBuffer 代理特征（深度反推法线 + 深度反推运动矢量）
    direct   [3,H,W]    该帧直接光
    i_warp   [3,H,W]    上一帧间接光按当前相机重投影
    i_true   [3,H,W]    该帧真实间接光 max(N−D,0)
    ref      [3,H,W]    RF 完整输出（伪 GT，阶段一）
    edge     [1,H,W]    深度/法线边缘强度
    alpha_lbl[1,H,W]    置信度标签 clip(1−err/(τ·mean_err),0,1)

用法：
  # 自检（无需模型/数据）
  python tools/sacf_build_dataset.py --selftest

  # 真跑（需要 RF 权重与本机 GPU）
  python tools/sacf_build_dataset.py --h5_file tmp/c1_scenes/cbox.h5 \
      --out data/sacf/cbox --num_frames 16 --resolution 256

产物：data/sacf/<scene>/0000.npz ... + manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.hybrid.sacf_data import (  # noqa: E402
    alpha_target,
    edge_from_depth_normal,
    motion_from_depth,
    normals_from_depth,
    orbit_from_camera,
    pack_features,
    save_sample,
    scene_bounds,
)


def _selftest() -> int:
    torch.manual_seed(0)
    b, n, h = 1, 2, 32
    depth = torch.rand(b, n, h, h, 1) * 4 + 2.0
    depth_prev = torch.rand(b, n, h, h, 1) * 4 + 2.0
    fov = torch.full((b, n, 1), 37.5)
    normal = normals_from_depth(depth, fov)
    assert normal.shape == (b, n, h, h, 3), normal.shape
    unit = normal.norm(dim=-1)
    assert torch.allclose(unit, torch.ones_like(unit), atol=1e-4), unit.max()

    base = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    c2w0, fov0 = orbit_from_camera(
        base, torch.tensor([37.5]), torch.zeros(3), [-10.0, 0.0, 10.0]
    )
    assert c2w0.shape == (1, 3, 4, 4), c2w0.shape
    c2w1, fov1 = orbit_from_camera(
        base, torch.tensor([37.5]), torch.zeros(3), [-10.0, 0.0, 10.0]
    )
    assert torch.allclose(c2w0, c2w1)

    motion, valid = motion_from_depth(
        depth[:, :1], c2w0[:, :1], fov0[:, :1], c2w0[:, :1], fov0[:, :1]
    )
    assert motion.shape == (1, 1, h, h, 2), motion.shape
    # 同相机 → 运动矢量应为 0（内部像素，边界可能因 clamp 略有偏差）
    assert float(motion[..., 1:-1, 1:-1, :].abs().max()) < 1e-3, motion.abs().max()

    i_true = torch.rand(b, n, h, h, 3)
    i_warp = (i_true + 0.02 * torch.randn_like(i_true)).clamp_min(0)
    feats = pack_features(depth, normal, motion.repeat(1, n, 1, 1, 1), i_warp)
    assert feats.shape == (b, n, h, h, 11), feats.shape
    assert torch.isfinite(feats).all()

    edge = edge_from_depth_normal(depth, normal)
    assert edge.shape == (b, n, h, h, 1), edge.shape
    assert edge.min() >= 0 and edge.max() <= 1.0

    lbl = alpha_target(i_warp, i_true)
    assert lbl.shape == (b, n, h, h, 1) and lbl.min() >= 0 and lbl.max() <= 1.0

    out = Path("out/sacf_selftest")
    # 约定：npz 里存 BHWC（与真实样本一致），SACFDataset 读取时转 CHW
    save_sample(out / "0000.npz", features=feats[0, 0], direct=torch.zeros(h, h, 3),
                i_warp=i_warp[0, 0], i_true=i_true[0, 0], ref=i_true[0, 0],
                edge=edge[0, 0], alpha_lbl=lbl[0, 0])
    from renderformer.hybrid.sacf_data import SACFDataset

    ds = SACFDataset(out)
    item = ds[0]
    assert item.features.shape == (11, h, h), item.features.shape
    print(f"[selftest] SACF 数据链路通过（样本 {len(ds)} 个，特征 11 通道，写入 {out}）")
    return 0


def _load_h5(path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """加载场景并补 batch 维（RF 管线要求 [B,T,...]）。"""
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene

    data = add_batch_dim(load_h5_scene(path), device)
    return {
        "triangles": data["triangles"],
        "texture": data["texture"],
        "vn": data["vn"],
        "mask": data["mask"],
        "c2w": data["c2w"],
        "fov": data["fov"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="构造 SACF 样本（无 Blender）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--h5_file", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--num_frames", type=int, default=16)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--backend", type=str, default="auto", choices=["auto", "lite", "nvdiffrast"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--fov_deg", type=float, default=37.5)
    ap.add_argument("--start_deg", type=float, default=-20.0)
    ap.add_argument("--end_deg", type=float, default=20.0)
    ap.add_argument("--elevation_deg", type=float, default=15.0)
    ap.add_argument("--distance_scale", type=float, default=2.6)
    ap.add_argument("--alpha_tau", type=float, default=2.0)
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if not args.h5_file:
        ap.error("--h5_file 必填（或使用 --selftest）")

    scene = Path(args.h5_file).stem
    out_dir = Path(args.out) if args.out else Path("data/sacf") / scene
    out_dir.mkdir(parents=True, exist_ok=True)

    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]

    print(f"[sacf] 加载场景 {args.h5_file}")
    scene_data = _load_h5(args.h5_file, device)
    tris, tex, vn = scene_data["triangles"], scene_data["texture"], scene_data["vn"]
    mask = scene_data["mask"]
    center, radius = scene_bounds(tris)
    angles = [
        args.start_deg + (args.end_deg - args.start_deg) * (i / max(1, args.num_frames - 1))
        for i in range(args.num_frames)
    ]
    c2w, fov = orbit_from_camera(
        scene_data["c2w"], scene_data["fov"], center, angles, device=device
    )
    print(f"[sacf] 相机路径 {tuple(c2w.shape)}，场景半径 {radius:.3f}")

    print(f"[sacf] 加载 RF {args.model_id}")
    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    direct = create_runtime_direct_renderer(backend=args.backend)

    manifest: Dict = {
        "version": 1,
        "scene": scene,
        "h5_file": str(args.h5_file),
        "resolution": args.resolution,
        "num_frames": args.num_frames,
        "model_id": args.model_id,
        "camera": {
            "fov_deg": args.fov_deg,
            "start_deg": args.start_deg,
            "end_deg": args.end_deg,
            "elevation_deg": args.elevation_deg,
            "distance_scale": args.distance_scale,
            "radius": float(radius),
            "center": [float(x) for x in center],
        },
        "features_source": "depth_derived",
        "alpha_tau": args.alpha_tau,
        "created": datetime.now().isoformat(timespec="seconds"),
        "samples": [],
    }

    prev: Optional[Dict[str, torch.Tensor]] = None
    t_start = time.perf_counter()
    for i in range(args.num_frames):
        t0 = time.perf_counter()
        c2w_i, fov_i = c2w[:, i : i + 1], fov[:, i : i + 1]
        with torch.no_grad():
            hdr_n, _info = rf.render(
                triangles=tris, texture=tex, mask=mask, vn=vn,
                c2w=c2w_i, fov=fov_i, resolution=args.resolution,
                torch_dtype=dtype, return_vi_cache_info=True,
            )
            hdr_d, depth = direct.render(tris, tex, vn, mask, c2w_i, fov_i, args.resolution)
        hdr_n = hdr_n.float()
        hdr_d = hdr_d.float()
        depth = depth.float()
        i_true = (hdr_n - hdr_d).clamp_min(0.0)

        if prev is None:
            prev = {"i_true": i_true, "depth": depth, "c2w": c2w_i, "fov": fov_i}
            print(f"[sacf] frame 0 作为起点（不产出样本）")
            continue

        from renderformer.c1.reproject import reproject_inverse_bilinear

        i_warp, _valid, hole = reproject_inverse_bilinear(
            prev["i_true"], prev["depth"], prev["c2w"], prev["fov"], c2w_i, fov_i, depth
        )
        normal = normals_from_depth(depth, fov_i)
        motion, mvalid = motion_from_depth(depth, prev["c2w"], prev["fov"], c2w_i, fov_i)
        motion = motion * mvalid  # 越界像素置零
        feats = pack_features(depth, normal, motion, i_warp)
        edge = edge_from_depth_normal(depth, normal)
        lbl = alpha_target(i_warp, i_true, tau=args.alpha_tau)

        name = f"{i:04d}.npz"
        save_sample(
            out_dir / name,
            features=feats[0, 0], direct=hdr_d[0, 0], i_warp=i_warp[0, 0],
            i_true=i_true[0, 0], ref=hdr_n[0, 0], edge=edge[0, 0], alpha_lbl=lbl[0, 0],
        )
        dt = (time.perf_counter() - t0) * 1000.0
        manifest["samples"].append(
            {
                "file": name,
                "frame": i,
                "hole_ratio": float(hole),
                "alpha_mean": float(lbl.mean()),
                "ms": round(dt, 1),
            }
        )
        print(f"[sacf] frame {i:02d}  hole={float(hole):.4f}  α_mean={float(lbl.mean()):.3f}  {dt:.0f} ms")
        prev = {"i_true": i_true, "depth": depth, "c2w": c2w_i, "fov": fov_i}

    manifest["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[sacf] 写出 {len(manifest['samples'])} 个样本到 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
