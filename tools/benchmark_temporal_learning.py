#!/usr/bin/env python3
"""Compare flow and SACF variants through the CacheFormer render entry point."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch

from temporal_training_data import orbit_from_camera, scene_bounds


def angles_for(name):
    if name == "smooth":
        return [15 * math.sin(2 * math.pi * i / 36) for i in range(36)]
    bursts = {2: 18, 7: -22, 14: 24, 19: -20, 26: 23, 31: -23}
    return [6 * math.sin(2 * math.pi * i / 17) + bursts.get(i, 0) for i in range(36)]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def benchmark(args):
    os.environ.setdefault("ATTN_IMPL", "sdpa")
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
    from renderformer.cache.vi_cache import ViewIndependentCache
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline
    from renderformer.utils.metrics import summarize

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    rf = RenderFormerRenderingPipeline.from_pretrained(args.model).to(device)
    direct = create_runtime_direct_renderer(backend="lite")
    args.out.mkdir(parents=True, exist_ok=True)
    coarse = {"flow_depth_scale": args.flow_depth_scale}
    learned = dict(coarse, flow_checkpoint=args.flow_checkpoint)
    sacf = dict(alpha_mode="sacf", sacf_checkpoint=args.sacf_checkpoint)
    variants = {
        "analytic_full": {},
        "analytic_coarse": coarse,
        "analytic_heuristic": dict(coarse, alpha_mode="heuristic"),
        "analytic_sacf": dict(coarse, **sacf),
        "learned": learned,
        "learned_sacf": dict(learned, **sacf),
    }
    rows, summary = [], []
    for name in args.scenes:
        scene = add_batch_dim(load_h5_scene(args.h5_dir / f"{name}.h5"), device)
        static = {key: scene[key] for key in ("triangles", "texture", "vn", "mask")}
        center, _ = scene_bounds(scene["triangles"])
        for trajectory in args.trajectories:
            cameras, fields = orbit_from_camera(scene["c2w"], scene["fov"], center,
                                                 angles_for(trajectory), device=device)
            frames = [dict(**static, c2w=c2w, fov=fov, resolution=args.resolution, torch_dtype=dtype)
                      for c2w, fov in zip(cameras.split(1, dim=1), fields.split(1, dim=1), strict=True)]
            cache = ViewIndependentCache(1)
            references = [rf.render(**frame, vi_cache=cache).float() for frame in frames]
            for method, options in variants.items():
                pipe = PrunedIndirectPipeline(
                    rf, warp_mode="flow", direct_mode="always", auto_align_direct=False,
                    direct_renderer=direct, depth_mode="raycast", refresh_every=3,
                    max_camera_rot_deg=math.inf, max_hole_ratio=1.0, **options,
                )
                for frame in frames[:3]:
                    pipe.render(**frame)
                pipe.reset()
                run = []
                for i, (frame, ref) in enumerate(zip(frames, references, strict=True)):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    result = pipe.render(**frame)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ms = (time.perf_counter() - start) * 1000.0
                    if result.refreshed != (i % 3 == 0):
                        raise RuntimeError(f"Unexpected refresh for {name}/{trajectory}/{method}/{i}")
                    error = float((result.hdr_fused.float() - ref).abs().mean())
                    if not math.isfinite(error):
                        raise RuntimeError(f"Non-finite output for {name}/{trajectory}/{method}/{i}")
                    run.append(dict(scene=name, trajectory=trajectory, method=method, frame=i,
                                    refreshed=result.refreshed, ms=ms, absL1=error,
                                    hole_ratio=result.meta.get("hole_ratio"),
                                    alpha_mean=result.meta.get("alpha_mean"),
                                    flow_mode=result.meta.get("flow_mode"),
                                    features_partial=result.meta.get("features_partial")))
                    if not result.refreshed and "sacf" in method and result.meta["features_partial"] != 0:
                        raise RuntimeError("SACF did not receive its 11 input features")
                rows.extend(run)
                skips = [r for r in run if not r["refreshed"]]
                errors = summarize(r["absL1"] for r in skips)
                rec = dict(scene=name, trajectory=trajectory, method=method,
                           skip_absL1=errors["mean"], skip_absL1_p95=errors["p95"],
                           skip_ms=summarize(r["ms"] for r in skips)["mean"],
                           all_ms=summarize(r["ms"] for r in run)["mean"],
                           skip_hole_ratio=summarize(r["hole_ratio"] for r in skips)["mean"])
                summary.append(rec)
                print(rec, flush=True)
            write_csv(args.out / "frames.csv", rows)
            write_csv(args.out / "summary.csv", summary)
    metadata = dict(model=args.model, resolution=args.resolution, device=str(device),
                    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    torch=str(torch.__version__), attention=os.environ["ATTN_IMPL"],
                    scenes=args.scenes, trajectories={name: angles_for(name) for name in args.trajectories},
                    refresh_every=3, flow_depth_scale=args.flow_depth_scale,
                    flow_checkpoint=str(args.flow_checkpoint), sacf_checkpoint=str(args.sacf_checkpoint))
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=["room", "tree"])
    parser.add_argument("--trajectories", nargs="+", choices=("smooth", "stress"), default=["smooth", "stress"])
    parser.add_argument("--out", type=Path, default=Path("out/temporal_learning/benchmark"))
    parser.add_argument("--h5-dir", type=Path, default=Path("tmp/c1_scenes"))
    parser.add_argument("--model", default="tmp/ablation_verified")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--flow-depth-scale", type=float, default=0.5)
    parser.add_argument("--flow-checkpoint", type=Path, default=Path("out/temporal_learning/flow/best.pt"))
    parser.add_argument("--sacf-checkpoint", type=Path, default=Path("out/temporal_learning/sacf/best.pt"))
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
