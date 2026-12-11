#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""时间分解（对应 3.3(d)）：把单帧耗时拆成 VI / VD / 深度 / 重投影 / Direct / 其他。

数据来源：`PrunedIndirectPipeline` 的 meta 字段（rf_ms / depth_ms / reproject_ms /
indirect_ms / direct_ms / total_ms）与 `RenderFormerRenderingPipeline` 的 vi_cache 命中标志。
输出一张堆叠柱状图的原始数据（CSV/JSON）+ 文本表，可直接喂给 make_figures.py。

用法：
  python tools/benchmark_phase_breakdown.py --selftest
  python tools/benchmark_phase_breakdown.py --h5_file tmp/c1_scenes/cbox.h5 --num_frames 12
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.utils.metrics import summarize  # noqa: E402

PHASES = ("rf_ms", "depth_ms", "direct_ms", "reproject_ms", "indirect_ms", "other_ms")


def _collect(meta: Dict, total: float) -> Dict[str, float]:
    """把 meta 里各段耗时取出来，剩下的归入 other（Python 调度/张量拷贝）。"""
    out = {p: float(meta.get(p, 0.0) or 0.0) for p in PHASES[:-1]}
    known = (
        out["rf_ms"]
        + out["depth_ms"]
        + out["direct_ms"]
        + out["reproject_ms"]
        + out["indirect_ms"]
    )
    out["other_ms"] = max(0.0, float(total) - known)
    return out


def _selftest() -> int:
    meta = {"rf_ms": 200.0, "reproject_ms": 10.0, "depth_ms": 0.0}
    row = _collect(meta, 230.0)
    assert abs(row["other_ms"] - 20.0) < 1e-6, row
    assert abs(sum(row.values()) - 230.0) < 1e-6
    print("[selftest] 时间分解归并通过（other = total - known）")
    return 0


def _run(args) -> int:
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.hybrid.sacf_data import orbit_from_camera, scene_bounds
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline
    from renderformer.cache.vi_cache import ViewIndependentCache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    scene = add_batch_dim(load_h5_scene(args.h5_file), device)
    tris, tex, vn = scene["triangles"], scene["texture"], scene["vn"]
    mask = scene["mask"]
    center, radius = scene_bounds(tris)
    angles = [
        args.start_deg + (args.end_deg - args.start_deg) * (i / max(1, args.num_frames - 1))
        for i in range(args.num_frames)
    ]
    c2w, fov = orbit_from_camera(scene["c2w"], scene["fov"], center, angles, device=device)

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    direct = create_runtime_direct_renderer(backend=args.backend)
    pipe = PrunedIndirectPipeline(
        rf, refresh_every=args.refresh_every, max_camera_rot_deg=args.max_rot,
        direct_mode=args.direct_mode, view_follow="reproject", quality_lock=True,
        depth_mode="raycast", warp_mode=args.warp_mode, occ_fill="push_pull",
        direct_renderer=direct, alpha=1.0,
        vi_cache=ViewIndependentCache(4) if args.use_vi_cache else None,
    )

    rows: List[Dict] = []
    with torch.no_grad():
        for i in range(args.num_frames):
            r = pipe.render(tris, tex, mask, vn, c2w[:, i : i + 1], fov[:, i : i + 1],
                            args.resolution, dtype)
            total = float(r.meta.get("total_ms", 0.0))
            row = {
                "frame": i,
                "refreshed": bool(r.refreshed),
                "reason": r.meta.get("refresh_reason", ""),
                "total_ms": total,
                **_collect(r.meta, total),
            }
            rows.append(row)
            print(f"[phase] f{i:02d} refresh={row['refreshed']!s:<5} total={total:7.1f} "
                  f"rf={row['rf_ms']:6.1f} reproj={row['reproject_ms']:5.1f} other={row['other_ms']:5.1f}")

    # 跳过 warmup 后按刷新/跳过分组聚合
    skip_first = min(2, max(0, len(rows) - 1))
    steady = rows[skip_first:]
    agg = {p: summarize([r[p] for r in steady]) for p in PHASES}
    agg_total = summarize([r["total_ms"] for r in steady])
    ref_frames = [r for r in steady if r["refreshed"]]
    skip_frames = [r for r in steady if not r["refreshed"]]

    def share(key: str, frames: List[Dict]) -> float:
        tot = sum(r["total_ms"] for r in frames)
        return sum(r[key] for r in frames) / tot if tot else float("nan")

    print("\n| 阶段 | 均值 ms | 占比（刷新帧） | 占比（跳过帧） |")
    print("|---|---:|---:|---:|")
    for p in PHASES:
        print(f"| {p} | {agg[p]['mean']:.1f} | {share(p, ref_frames)*100:.1f}% | "
              f"{share(p, skip_frames)*100:.1f}% |")
    print(f"\n稳态单帧 = {agg_total['mean']:.1f} ms（median {agg_total['median']:.1f}）"
          f"，刷新 {len(ref_frames)} / 跳过 {len(skip_frames)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "phase_breakdown.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "phase_breakdown.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "agg": agg, "agg_total": agg_total,
                   "h5": args.h5_file, "warp_mode": args.warp_mode}, f, indent=2)
    print(f"[phase] 写出 {out_dir/'phase_breakdown.csv'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="单帧耗时分解")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--h5_file", type=str, default="tmp/c1_scenes/cbox.h5")
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--num_frames", type=int, default=12)
    ap.add_argument("--refresh_every", type=int, default=3)
    ap.add_argument("--max_rot", type=float, default=25.0)
    ap.add_argument("--warp_mode", type=str, default="depth", choices=["analytic", "depth", "flow"])
    ap.add_argument("--direct_mode", type=str, default="stub", choices=["stub", "always", "refresh_only"])
    ap.add_argument("--use_vi_cache", action="store_true")
    ap.add_argument("--fov_deg", type=float, default=37.5)
    ap.add_argument("--start_deg", type=float, default=-20.0)
    ap.add_argument("--end_deg", type=float, default=20.0)
    ap.add_argument("--elevation_deg", type=float, default=15.0)
    ap.add_argument("--distance_scale", type=float, default=2.6)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", type=str, default="out/phase_breakdown")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
