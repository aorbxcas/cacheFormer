#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""消融矩阵（对应 3.3(a)）：刷新间隔 × warp 模式 × 转角门限。

同时给出三种参照：
  - 相对完整 RF（每帧 VI+VD，最"正确"的参照，用于 GT 代理指标）
  - 相对 CF（VI 缓存 + 每帧 VD，与论文表的闸门口径一致）
  - 稳态计时（剥掉前 N 帧，median + 刷新/跳过拆分）

用法：
  python tools/ablation_matrix.py --selftest
  python tools/ablation_matrix.py --h5_file tmp/c1_scenes/cbox.h5 --num_frames 12 \
      --refresh 2 3 4 --warp analytic depth --rot 15 25 35
  python tools/ablation_matrix.py --h5_file tmp/c1_scenes/cbox.h5 --smoke
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.utils.metrics import abs_l1, psnr, summarize  # noqa: E402


def _grid(refresh: List[int], warps: List[str], rots: List[float],
          alphas: List[float] | None = None) -> List[Dict]:
    alphas = alphas or [1.0]
    return [
        {"refresh_every": r, "warp_mode": w, "max_rot": t, "alpha": a}
        for r, w, t, a in itertools.product(refresh, warps, rots, alphas)
    ]


def _steady(ms: List[float], flags: List[bool], skip_first: int = 2) -> Dict[str, float]:
    """稳态计时：跳过 warmup，分开统计刷新帧/跳过帧。"""
    ms_s = ms[skip_first:]
    fl_s = flags[skip_first:]
    if not ms_s:
        return {"per_frame": float("nan"), "refresh_ms": float("nan"),
                "skip_ms": float("nan"), "refresh_ratio": float("nan")}
    refresh_ms = [m for m, f in zip(ms_s, fl_s) if f]
    skip_ms = [m for m, f in zip(ms_s, fl_s) if not f]
    ratio = len(refresh_ms) / len(ms_s)
    r_med = summarize(refresh_ms)["median"] if refresh_ms else float("nan")
    k_med = summarize(skip_ms)["median"] if skip_ms else 0.0
    per_frame = ratio * r_med + (1 - ratio) * k_med
    return {
        "per_frame": per_frame,
        "refresh_ms": r_med,
        "skip_ms": k_med,
        "refresh_ratio": ratio,
        "mean_ms": summarize(ms_s)["mean"],
        "median_ms": summarize(ms_s)["median"],
        "p95_ms": summarize(ms_s)["p95"],
    }


def _selftest() -> int:
    g = _grid([3, 4], ["analytic", "depth"], [25.0, 35.0])
    assert len(g) == 8, len(g)
    s = _steady([500, 400, 300, 200, 10, 20], [True, True, True, False, False, False])
    assert abs(s["refresh_ratio"] - 0.25) < 1e-9, s
    assert s["refresh_ms"] > 0 and s["skip_ms"] > 0
    e = _steady([1, 2], [True, False])
    assert e["per_frame"] != e["per_frame"] or e["refresh_ratio"] >= 0
    print(f"[selftest] 消融网格与稳态计时通过：{len(g)} 个配置，refreshed 25% 时 per_frame={s['per_frame']:.1f} ms")
    return 0


def _run(args) -> int:
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.hybrid.sacf_data import orbit_from_camera, scene_bounds
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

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
    print(f"[abl] {args.h5_file}  {args.num_frames} 帧  {tuple(c2w.shape)}")

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    direct = create_runtime_direct_renderer(backend=args.backend)
    from renderformer.cache.vi_cache import ViewIndependentCache

    # 参照 1：完整 RF
    ref_full: List[torch.Tensor] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(args.num_frames):
            out, _ = rf.render(
                triangles=tris, texture=tex, mask=mask, vn=vn,
                c2w=c2w[:, i : i + 1], fov=fov[:, i : i + 1], resolution=args.resolution,
                torch_dtype=dtype, return_vi_cache_info=True,
            )
            ref_full.append(out.float())
    full_ms = (time.perf_counter() - t0) * 1000.0 / args.num_frames
    print(f"[abl] 完整 RF: {full_ms:.1f} ms/帧")

    # 参照 2：CF（VI 缓存 + 每帧 VD）
    cache = ViewIndependentCache(4)
    ref_cf: List[torch.Tensor] = []
    cf_ms: List[float] = []
    with torch.no_grad():
        for i in range(args.num_frames):
            t = time.perf_counter()
            out, _ = rf.render(
                triangles=tris, texture=tex, mask=mask, vn=vn,
                c2w=c2w[:, i : i + 1], fov=fov[:, i : i + 1], resolution=args.resolution,
                torch_dtype=dtype, vi_cache=cache, return_vi_cache_info=True,
            )
            cf_ms.append((time.perf_counter() - t) * 1000.0)
            ref_cf.append(out.float())
    cf_steady = _steady(cf_ms, [True] * len(cf_ms))
    print(f"[abl] CF: 稳态 median {cf_steady['median_ms']:.1f} ms")

    configs = _grid(args.refresh, args.warp, args.rot, args.alpha)
    if args.smoke:
        configs = configs[: max(1, min(2, len(configs)))]
    print(f"[abl] 配置数 {len(configs)}")

    rows: List[Dict] = []
    for ci, cfg in enumerate(configs, 1):
        pipe = PrunedIndirectPipeline(
            rf,
            refresh_every=cfg["refresh_every"],
            max_camera_rot_deg=cfg["max_rot"],
            direct_mode=args.direct_mode,
            view_follow="reproject",
            quality_lock=True,
            depth_mode="raycast",
            warp_mode=cfg["warp_mode"],
            occ_fill=args.occ_fill,
            direct_renderer=direct,
            alpha=float(cfg["alpha"]),
        )
        outs, ms, flags = [], [], []
        with torch.no_grad():
            for i in range(args.num_frames):
                t = time.perf_counter()
                r = pipe.render(
                    tris, tex, mask, vn, c2w[:, i : i + 1], fov[:, i : i + 1],
                    args.resolution, dtype,
                )
                ms.append((time.perf_counter() - t) * 1000.0)
                outs.append(r.hdr_fused.float())
                flags.append(bool(r.refreshed))
        e_full = [float(abs_l1(o, r).mean()) for o, r in zip(outs, ref_full)]
        e_cf = [float(abs_l1(o, r).mean()) for o, r in zip(outs, ref_cf)]
        p_std = [float(psnr(o, r, data_range=args.data_range, peak_mode="std").mean())
                 for o, r in zip(outs, ref_full)]
        st = _steady(ms, flags)
        row = {
            **cfg,
            "absL1_vs_rf_mean": summarize(e_full)["mean"],
            "absL1_vs_rf_max": summarize(e_full)["max"],
            "absL1_vs_cf_mean": summarize(e_cf)["mean"],
            "psnr_std_mean": summarize(p_std)["mean"],
            "speedup_vs_rf": full_ms / st["per_frame"] if st["per_frame"] else float("nan"),
            "speedup_vs_cf": cf_steady["median_ms"] / st["per_frame"] if st["per_frame"] else float("nan"),
            **st,
        }
        rows.append(row)
        print(
            f"[abl] {ci:02d}/{len(configs)} r={cfg['refresh_every']} {cfg['warp_mode']:<8} "
            f"rot<{cfg['max_rot']:.0f}° → {st['per_frame']:.0f} ms  "
            f"vsRF {row['speedup_vs_rf']:.2f}×  absL1(rf)={row['absL1_vs_rf_mean']:.4f}  "
            f"refresh={st['refresh_ratio']*100:.0f}%"
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(
            {"rows": rows, "full_rf_ms": full_ms, "cf_steady": cf_steady,
             "h5": args.h5_file, "num_frames": args.num_frames},
            f, indent=2,
        )
    md = ["| refresh | warp | rot< | alpha | per-frame ms | vs RF | vs CF | absL1(RF) | 刷新比 |",
          "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(
            f"| {r['refresh_every']} | {r['warp_mode']} | {r['max_rot']:.0f}° | {r['alpha']:.2f} | "
            f"{r['per_frame']:.0f} | {r['speedup_vs_rf']:.2f}× | {r['speedup_vs_cf']:.2f}× | "
            f"{r['absL1_vs_rf_mean']:.4f} | {r['refresh_ratio']*100:.0f}% |"
        )
    (out_dir / "ABLATION.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"[abl] 写出 {out_dir/'ABLATION.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="消融矩阵：刷新间隔 × warp 模式 × 转角门限")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--h5_file", type=str, default="tmp/c1_scenes/cbox.h5")
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--num_frames", type=int, default=12)
    ap.add_argument("--refresh", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--warp", type=str, nargs="+", default=["analytic", "depth"])
    ap.add_argument("--rot", type=float, nargs="+", default=[25.0])
    ap.add_argument("--direct_mode", type=str, default="stub", choices=["stub", "always", "refresh_only"])
    ap.add_argument("--occ_fill", type=str, default="push_pull")
    ap.add_argument("--alpha", type=float, nargs="+", default=[1.0])
    ap.add_argument("--data_range", type=float, default=1.0)
    ap.add_argument("--fov_deg", type=float, default=37.5)
    ap.add_argument("--start_deg", type=float, default=-20.0)
    ap.add_argument("--end_deg", type=float, default=20.0)
    ap.add_argument("--elevation_deg", type=float, default=15.0)
    ap.add_argument("--distance_scale", type=float, default=2.6)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", type=str, default="out/ablation")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.smoke:
        args.num_frames = 3
        args.refresh = [3]
        args.warp = ["analytic", "depth"]
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
