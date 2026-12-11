#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""消融矩阵（对应 3.3(a)）：刷新间隔 × warp 模式 × 转角门限。

同时给出三种参照：
  - 相对完整 RF（每帧 VI+VD，最"正确"的参照，用于 GT 代理指标）
  - 相对 CF（VI 缓存 + 每帧 VD，与论文表的闸门口径一致）
  - 稳态计时（剔掉前 N 帧，报告实际均值、P95 和刷新/跳过拆分）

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
import math
import os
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
    refresh_ms = [m for m, f in zip(ms_s, fl_s) if f]
    skip_ms = [m for m, f in zip(ms_s, fl_s) if not f]
    ratio = len(refresh_ms) / len(ms_s) if ms_s else float("nan")
    refreshed = summarize(refresh_ms)
    skipped = summarize(skip_ms)
    r_med = refreshed["median"]
    k_med = skipped["median"]
    per_frame = (ratio * r_med if refresh_ms else 0.0) + (
        (1 - ratio) * k_med if skip_ms else 0.0
    ) if ms_s else float("nan")
    summary = summarize(ms_s)
    return {
        "per_frame": per_frame,
        "refresh_ms": r_med,
        "skip_ms": k_med,
        "refresh_mean_ms": refreshed["mean"],
        "skip_mean_ms": skipped["mean"],
        "refresh_ratio": ratio,
        "mean_ms": summary["mean"],
        "median_ms": summary["median"],
        "p95_ms": summary["p95"],
        "steady_n": len(ms_s),
        "steady_refresh_n": len(refresh_ms),
    }


def _selftest() -> int:
    g = _grid([3, 4], ["analytic", "depth"], [25.0, 35.0])
    assert len(g) == 8, len(g)
    s = _steady([500, 400, 300, 200, 10, 20], [True, True, True, False, False, False])
    assert abs(s["refresh_ratio"] - 0.25) < 1e-9, s
    assert s["refresh_ms"] > 0 and s["skip_ms"] > 0
    e = _steady([1, 2], [True, False])
    assert math.isnan(e["per_frame"]) and e["steady_n"] == 0, e
    e = _steady([300, 20, 10], [True, False, False])
    assert e["per_frame"] == 10 and e["refresh_ratio"] == 0, e
    e = _steady([300, 200, 100], [True, True, True])
    assert e["per_frame"] == 100 and e["refresh_ratio"] == 1, e
    print(f"[selftest] 消融网格与稳态计时通过：{len(g)} 个配置，refreshed 25% 时 per_frame={s['per_frame']:.1f} ms")
    return 0


def _timed(device, render, **kwargs):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = render(**kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, (time.perf_counter() - start) * 1000.0


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _json_finite(value):
    if isinstance(value, dict):
        return {k: _json_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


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
    center, _ = scene_bounds(tris)
    angles = args.camera_angles or [
        args.start_deg + (args.end_deg - args.start_deg) * (i / max(1, args.num_frames - 1))
        for i in range(args.num_frames)
    ]
    c2w, fov = orbit_from_camera(scene["c2w"], scene["fov"], center, angles, device=device)
    print(f"[abl] {args.h5_file}  {args.num_frames} 帧  {tuple(c2w.shape)}")

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    direct = create_runtime_direct_renderer(backend=args.backend)
    from renderformer.cache.vi_cache import ViewIndependentCache
    frame_kwargs = [
        dict(triangles=tris, texture=tex, mask=mask, vn=vn,
             c2w=c2w[:, i : i + 1], fov=fov[:, i : i + 1],
             resolution=args.resolution, torch_dtype=dtype)
        for i in range(args.num_frames)
    ]
    baseline_ms = {}
    refs = {}
    with torch.no_grad():
        for name, cache in (("rf", None), ("cf", ViewIndependentCache(4))):
            times, images = [], []
            for kwargs in frame_kwargs:
                (image, _), elapsed = _timed(
                    device, rf.render, **kwargs, vi_cache=cache, return_vi_cache_info=True,
                )
                times.append(elapsed)
                images.append(image.float())
            baseline_ms[name] = times
            refs[name] = images
    ref_full, ref_cf = refs["rf"], refs["cf"]
    full_steady = _steady(baseline_ms["rf"], [True] * args.num_frames, args.warmup)
    cf_steady = _steady(baseline_ms["cf"], [True] * args.num_frames, args.warmup)
    full_ms = full_steady["mean_ms"]
    print(f"[abl] RF {full_ms:.1f} ms, CF {cf_steady['mean_ms']:.1f} ms (steady mean)")

    configs = [
        {**cfg, "occ_fill": fill, "vi_cache": cache}
        for cfg, fill, cache in itertools.product(
            _grid(args.refresh, args.warp, args.rot, args.alpha), args.occ_fill, args.vi_cache,
        )
    ]
    if args.smoke:
        configs = configs[: max(1, min(2, len(configs)))]
    print(f"[abl] 配置数 {len(configs)}")

    rows: List[Dict] = []
    frame_rows: List[Dict] = []
    for ci, cfg in enumerate(configs, 1):
        warp = cfg["warp_mode"]
        pipe = PrunedIndirectPipeline(
            rf,
            refresh_every=cfg["refresh_every"],
            max_camera_rot_deg=math.inf if args.fixed_schedule else cfg["max_rot"],
            max_hole_ratio=1.0 if args.fixed_schedule else args.max_hole_ratio,
            direct_mode=args.direct_mode,
            view_follow="freeze" if warp == "freeze" else "reproject",
            quality_lock=True,
            depth_mode="analytic" if warp == "plane" else "raycast",
            warp_mode="analytic" if warp in ("plane", "freeze") else warp,
            occ_fill=cfg["occ_fill"],
            enable_vi_cache=cfg["vi_cache"] == "on",
            direct_renderer=direct,
            alpha=float(cfg["alpha"]),
        )
        outs, ms, flags, metas = [], [], [], []
        with torch.no_grad():
            for kwargs in frame_kwargs:
                r, elapsed = _timed(device, pipe.render, **kwargs)
                ms.append(elapsed)
                outs.append(r.hdr_fused.float())
                flags.append(bool(r.refreshed))
                metas.append(r.meta)
        if args.fixed_schedule:
            expected = [i % cfg["refresh_every"] == 0 for i in range(args.num_frames)]
            if flags != expected:
                raise RuntimeError(f"Fixed refresh schedule violated for {cfg}: {flags}")
        e_full = [float(abs_l1(o, r).mean()) for o, r in zip(outs, ref_full)]
        e_cf = [float(abs_l1(o, r).mean()) for o, r in zip(outs, ref_cf)]
        if not all(math.isfinite(e) for e in e_full + e_cf):
            raise RuntimeError(f"Non-finite frame error for {cfg}")
        p_std = [float(psnr(o, r, data_range=args.data_range, peak_mode="std").mean())
                 for o, r in zip(outs, ref_full)]
        st = _steady(ms, flags, args.warmup)
        rf_err = summarize(e_full)
        skip_err = summarize(e for e, refreshed in zip(e_full, flags) if not refreshed)
        for i, meta in enumerate(metas):
            frame_rows.append({
                "config_id": ci, "frame": i, "camera_angle_deg": angles[i],
                "warmup": i < args.warmup, "refreshed": flags[i],
                "refresh_reason": meta["refresh_reason"],
                "vi_cache_hit": meta.get("vi_cache_hit"),
                "ms": ms[i], "rf_ms": baseline_ms["rf"][i], "cf_ms": baseline_ms["cf"][i],
                "absL1_vs_rf": e_full[i], "absL1_vs_cf": e_cf[i], "psnr_std": p_std[i],
                "hole_ratio": meta.get("hole_ratio"), "occ_ratio": meta.get("occ_ratio"),
                "depth_fill_ratio": meta.get("depth_fill_ratio"),
            })
        row = {
            **cfg,
            "config_id": ci,
            "fixed_schedule": args.fixed_schedule,
            "absL1_vs_rf_mean": rf_err["mean"],
            "absL1_vs_rf_p95": rf_err["p95"],
            "absL1_vs_rf_max": rf_err["max"],
            "absL1_vs_cf_mean": summarize(e_cf)["mean"],
            "skip_absL1_vs_rf_mean": skip_err["mean"],
            "skip_absL1_vs_rf_p95": skip_err["p95"],
            "skip_absL1_vs_rf_max": skip_err["max"],
            "skip_n": int(skip_err["n"]),
            "refreshed_n": sum(flags),
            "vi_hit_n": sum(meta.get("vi_cache_hit") is True for meta in metas),
            "over_008_n": sum(e >= 0.08 for e in e_full),
            "psnr_std_mean": summarize(p_std)["mean"],
            **st,
            "weighted_median_ms": st["per_frame"],
            "per_frame": st["mean_ms"],
            "speedup_vs_rf": full_ms / st["mean_ms"],
            "speedup_vs_cf": cf_steady["mean_ms"] / st["mean_ms"],
        }
        rows.append(row)
        print(
            f"[abl] {ci:02d}/{len(configs)} r={cfg['refresh_every']} {cfg['warp_mode']:<8} "
            f"{cfg['occ_fill']} VI={cfg['vi_cache']} → {st['mean_ms']:.0f} ms  "
            f"vsRF {row['speedup_vs_rf']:.2f}×  absL1(rf)={row['absL1_vs_rf_mean']:.4f}  "
            f"refresh={st['refresh_ratio']*100:.0f}%"
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "ablation.csv", rows)
    _write_csv(out_dir / "frames.csv", frame_rows)
    with open(out_dir / "ablation.json", "w", encoding="utf-8") as f:
        json.dump(
            _json_finite({
                "rows": rows, "full_rf_ms": full_ms, "cf_steady": cf_steady,
                "rf_steady": full_steady, "h5": args.h5_file, "num_frames": args.num_frames,
                "config": vars(args), "camera_angles_deg": angles,
                "attention": os.getenv("ATTN_IMPL"), "torch": torch.__version__,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "direct_backend": type(direct).__name__,
            }),
            f, indent=2, allow_nan=False,
        )
    md = ["| R | warp | fill | VI | mean ms | P95 ms | vs RF | vs CF | absL1(RF) | skip max | refreshed |",
          "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(
            f"| {r['refresh_every']} | {r['warp_mode']} | {r['occ_fill']} | {r['vi_cache']} | "
            f"{r['mean_ms']:.1f} | {r['p95_ms']:.1f} | {r['speedup_vs_rf']:.2f}× | {r['speedup_vs_cf']:.2f}× | "
            f"{r['absL1_vs_rf_mean']:.4f} | {r['skip_absL1_vs_rf_max']:.4f} | {r['refreshed_n']} |"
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
    ap.add_argument("--warp", nargs="+", default=["analytic", "depth"],
                    choices=["analytic", "depth", "flow", "plane", "freeze"],
                    help="analytic preserves the historical raycast path; plane uses analytic depth")
    ap.add_argument("--rot", type=float, nargs="+", default=[25.0])
    ap.add_argument("--direct_mode", type=str, default="stub", choices=["stub", "always", "refresh_only"])
    ap.add_argument("--occ_fill", nargs="+", default=["push_pull"], choices=["none", "dilate", "push_pull"])
    ap.add_argument("--vi_cache", nargs="+", default=["on"], choices=["on", "off"])
    ap.add_argument("--fixed_schedule", action="store_true", help="Disable camera and hole guards")
    ap.add_argument("--max_hole_ratio", type=float, default=0.35)
    ap.add_argument("--warmup", type=int, default=2, help="Leading frames excluded from timing only")
    ap.add_argument("--camera_angles", type=float, nargs="+", help="Explicit orbit angles, one per frame")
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
    if args.camera_angles:
        args.num_frames = len(args.camera_angles)
    if not 0 <= args.warmup < args.num_frames:
        ap.error("--warmup must be less than the number of frames")
    if min(args.refresh) < 1:
        ap.error("--refresh values must be positive")
    if not 0 <= args.max_hole_ratio <= 1:
        ap.error("--max_hole_ratio must be in [0, 1]")
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
