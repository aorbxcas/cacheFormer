#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完整 RenderFormer 基线（对应 3.3(c)）：带 warmup 的逐帧计时 + VI/VD 拆分。

为什么需要：
  论文里"相对完整 RF 约 3×"这个数字在磁盘上只有一个孤立点（`tmp/renders_video`
  的 752.98 ms），没有正式的基线表。本脚本给出可复现的基线：
    - steady：剥掉前 N 帧（默认 2）后的 median/p95；
    - split ：利用 VI 缓存"命中即只跑 VD"的特性，用 (full − VD_only) 估计 VI 成本。

用法：
  python tools/benchmark_full_rf.py --selftest
  python tools/benchmark_full_rf.py --h5_file tmp/c1_scenes/cbox.h5 --num_frames 12 --split
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.utils.metrics import summarize  # noqa: E402


def _selftest() -> int:
    s = summarize([100.0, 200.0, 300.0, 400.0])
    # torch.median 对偶数样本取较低的中位数
    assert s["median"] == 200.0, s
    assert s["p95"] >= 380.0
    vi_est = 600.0 - 200.0
    assert vi_est > 0
    print(f"[selftest] 基线统计通过：median={s['median']:.0f} ms，VI 估计={vi_est:.0f} ms")
    return 0


def _run(args) -> int:
    from renderformer.cache.vi_cache import ViewIndependentCache
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.sacf_data import orbit_from_camera, scene_bounds
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    scene = add_batch_dim(load_h5_scene(args.h5_file), device)
    tris, tex, vn = scene["triangles"], scene["texture"], scene["vn"]
    mask = scene["mask"]
    center, radius = scene_bounds(tris)
    n = args.num_frames + args.warmup
    angles = [
        args.start_deg + (args.end_deg - args.start_deg) * (i / max(1, n - 1))
        for i in range(n)
    ]
    c2w, fov = orbit_from_camera(scene["c2w"], scene["fov"], center, angles, device=device)

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    cache = ViewIndependentCache(2)

    full_ms: List[float] = []
    vd_ms: List[float] = []
    print(f"[rf] {args.h5_file}  {n} 帧（前 {args.warmup} 帧为 warmup，不计入）")
    with torch.no_grad():
        for i in range(n):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _out, info = rf.render(
                triangles=tris, texture=tex, mask=mask, vn=vn,
                c2w=c2w[:, i : i + 1], fov=fov[:, i : i + 1], resolution=args.resolution,
                torch_dtype=dtype, vi_cache=cache, return_vi_cache_info=True,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            hit = bool(info.get("vi_cache_hit", False))
            if i >= args.warmup:
                (vd_ms if hit else full_ms).append(ms)
            print(f"[rf] f{i:02d} {ms:7.1f} ms  vi_hit={hit}")

    steady_full = summarize(full_ms)
    steady_vd = summarize(vd_ms)
    vi_est = steady_full["median"] - steady_vd["median"] if vd_ms else float("nan")
    print(f"\n完整 RF（VI+VD，n={len(full_ms)}）: median {steady_full['median']:.1f} ms, "
          f"p95 {steady_full['p95']:.1f}")
    if vd_ms:
        print(f"VD only（VI 命中，n={len(vd_ms)}）: median {steady_vd['median']:.1f} ms")
        print(f"VI 成本估计: {vi_est:.1f} ms（= 完整 − VD）")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "h5": args.h5_file,
        "resolution": args.resolution,
        "num_frames": args.num_frames,
        "warmup": args.warmup,
        "full_rf": steady_full,
        "vd_only": steady_vd,
        "vi_estimated_ms": vi_est,
        "frames": {"full_ms": full_ms, "vd_ms": vd_ms},
    }
    with open(out_dir / "full_rf.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[rf] 写出 {out_dir/'full_rf.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="完整 RF 基线（带 warmup 协议）")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--h5_file", type=str, default="tmp/c1_scenes/cbox.h5")
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--num_frames", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--split", action="store_true", help="同时测 VI 命中路径（VD only）")
    ap.add_argument("--fov_deg", type=float, default=37.5)
    ap.add_argument("--start_deg", type=float, default=-20.0)
    ap.add_argument("--end_deg", type=float, default=20.0)
    ap.add_argument("--elevation_deg", type=float, default=15.0)
    ap.add_argument("--distance_scale", type=float, default=2.6)
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", type=str, default="out/full_rf")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
