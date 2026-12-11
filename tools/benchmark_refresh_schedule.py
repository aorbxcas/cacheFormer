#!/usr/bin/env python3
"""Repeat the RenderFormer baselines and compare schedules at equal refresh counts."""

from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path

import torch


def evenly_spaced(frame_count: int, refresh_count: int) -> list[int]:
    # Distribute refreshes over [0, frame_count), anchored at frame zero.
    return [i * frame_count // refresh_count for i in range(refresh_count)]


def trajectories() -> dict[str, list[float]]:
    frame_count = 60
    smooth = [20 * math.sin(2 * math.pi * i / frame_count) for i in range(frame_count)]
    bursts = {2: 34, 8: -35, 15: 32, 19: -34, 26: 36,
              34: -37, 40: 35, 44: -35, 51: 34, 57: -34}
    stress = [6 * math.sin(2 * math.pi * i / 19) + bursts.get(i, 0)
              for i in range(frame_count)]
    return {"smooth": smooth, "stress": stress}


def run_sequence(rf, direct, frames, method, schedule, references=None):
    from ablation_matrix import _timed
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
    from renderformer.cache.vi_cache import ViewIndependentCache
    from renderformer.utils.metrics import abs_l1

    if method in ("rf", "vi_only"):
        cache = ViewIndependentCache(4) if method == "vi_only" else None
        render = partial(rf.render, vi_cache=cache, return_vi_cache_info=True)
    else:
        adaptive = method == "adaptive"
        pipe = PrunedIndirectPipeline(
            rf, refresh_every=3 if adaptive else len(frames) + 1,
            max_camera_rot_deg=25.0 if adaptive else math.inf,
            max_hole_ratio=0.35 if adaptive else 1.0,
            direct_mode="stub", quality_lock=True, depth_mode="raycast",
            warp_mode="depth", occ_fill="push_pull", direct_renderer=direct,
        )
        render = pipe.render

    rows, images = [], []
    for i, kwargs in enumerate(frames):
        if method in ("rf", "vi_only"):
            (image, meta), ms = _timed(rf.device, render, **kwargs)
            refreshed, reason = True, "every_frame"
        else:
            result, ms = _timed(rf.device, render, **kwargs, force_refresh=i in schedule)
            image, meta = result.hdr_fused, result.meta
            refreshed, reason = result.refreshed, result.meta["refresh_reason"]
        rows.append({"frame": i, "ms": ms, "refreshed": refreshed, "reason": reason,
                     "vi_hit": meta.get("vi_cache_hit"), "hole_ratio": meta.get("hole_ratio")})
        images.append(image)

    if references is not None:
        for row, image, reference in zip(rows, images, references, strict=True):
            error = float(abs_l1(image, reference).mean())
            if not math.isfinite(error):
                raise RuntimeError(f"Non-finite error for {method} at frame {row['frame']}")
            row["absL1_vs_rf"] = error
    return rows, images


def measure(rf, direct, frames, trajectory, angles, repeat_count):
    from renderformer.utils.metrics import summarize

    methods = ["rf", "vi_only", "fixed_r3"] if trajectory == "smooth" else [
        "rf", "vi_only", "fixed_matched", "adaptive",
    ]
    schedules = {"fixed_r3": set(range(0, len(frames), 3))}
    # Untimed for the report. Use the ordinary online policy to determine only
    # the count, then give the fixed schedule no information about trigger frames.
    expected_adaptive = None
    if trajectory == "stress":
        pilot, _ = run_sequence(rf, direct, frames, "adaptive", set())
        expected_adaptive = [row["frame"] for row in pilot if row["refreshed"]]
        schedules["fixed_matched"] = set(evenly_spaced(len(frames), len(expected_adaptive)))
    # Warm the model and kernels with disposable pipeline state. Every measured
    # run then starts with empty caches and includes its first frame.
    for method in methods:
        run_sequence(rf, direct, frames[:6], method, schedules.get(method, set()))

    references = None
    # RF first for reference generation, reverse on the second repeat, and
    # rotate on subsequent repeats to vary method order on the shared GPU.
    per_frame, per_run = [], []
    for repeat in range(repeat_count):
        shift = repeat // 2 % len(methods)
        order = methods[shift:] + methods[:shift]
        if repeat % 2:
            order.reverse()
        for method in order:
            schedule = schedules.get(method, set())
            rows, images = run_sequence(rf, direct, frames, method, schedule, references)
            if references is None:
                references = images
                for row, image in zip(rows, references, strict=True):
                    if not torch.isfinite(image).all():
                        raise RuntimeError(f"Non-finite reference at frame {row['frame']}")
                    row["absL1_vs_rf"] = 0.0
            refreshed = [row["frame"] for row in rows if row["refreshed"]]
            if (method == "adaptive" and refreshed != expected_adaptive) or (
                method.startswith("fixed_") and refreshed != sorted(schedule)
            ):
                raise RuntimeError(f"Unexpected refresh schedule for {method}: {refreshed}")
            hits = sum(row["vi_hit"] is True for row in rows)
            expected_hits = 0 if method == "rf" else len(refreshed) - 1
            if hits != expected_hits:
                raise RuntimeError(f"Unexpected VI cache hits for {method}: {hits}")

            latency = summarize(row["ms"] for row in rows)
            errors = summarize(row["absL1_vs_rf"] for row in rows)
            run = {"trajectory": trajectory, "repeat": repeat + 1, "method": method,
                   "refresh_n": len(refreshed), "vi_hits": hits, "mean_ms": latency["mean"],
                   "p95_ms": latency["p95"], "mean_absL1": errors["mean"],
                   "max_absL1": errors["max"],
                   "over_008_n": sum(row["absL1_vs_rf"] >= 0.08 for row in rows)}
            per_run.append(run)
            for row in rows:
                per_frame.append({"trajectory": trajectory, "repeat": repeat + 1, "method": method,
                                  "angle_deg": angles[row["frame"]], **row})
            print(f"[{trajectory} {repeat + 1}/{repeat_count}] {method}: {len(refreshed)} refreshes, "
                  f"{latency['mean']:.1f} ms mean, {errors['max']:.4f} max absL1, "
                  f"{run['over_008_n']} frames >= 0.08")
    return per_frame, per_run


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=["crystals", "cbox", "tree", "room", "shader-ball"])
    parser.add_argument("--h5_dir", type=Path, default=Path("tmp/c1_scenes"))
    parser.add_argument("--model", default="tmp/ablation_verified")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trajectories", nargs="+", choices=("smooth", "stress"),
                        default=["smooth", "stress"])
    parser.add_argument("--out", type=Path, default=Path("out/ablation_long_sequences"))
    args = parser.parse_args()
    if args.repeats < 1 or args.resolution < 1:
        parser.error("--repeats and --resolution must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")

    os.environ.setdefault("ATTN_IMPL", "sdpa")
    from ablation_matrix import _write_csv
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.hybrid.sacf_data import orbit_from_camera, scene_bounds
    from renderformer.layers.attention import ATTN
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model).to(torch.device("cuda"))
    direct = create_runtime_direct_renderer(backend="lite")
    for scene_name in args.scenes:
        scene = add_batch_dim(load_h5_scene(args.h5_dir / f"{scene_name}.h5"), rf.device)
        static = {key: scene[key] for key in ("triangles", "texture", "vn", "mask")}
        center, _ = scene_bounds(scene["triangles"])
        scene_out = args.out / scene_name
        scene_out.mkdir(parents=True, exist_ok=True)
        print(f"[scene] {scene_name}, {scene['triangles'].shape[1]} triangles")
        metadata = {"scene": scene_name, "triangles": scene["triangles"].shape[1],
                    "model": args.model, "torch": str(torch.__version__),
                    "gpu": torch.cuda.get_device_name(rf.device), "attention": ATTN,
                    "resolution": args.resolution, "precision": "fp16", "repeats": args.repeats,
                    "backend": "lite", "trajectories": trajectories()}
        (scene_out / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for name in args.trajectories:
            angles = metadata["trajectories"][name]
            c2w, fov = orbit_from_camera(scene["c2w"], scene["fov"], center, angles, device=rf.device)
            frames = [dict(**static, c2w=c2w[:, i:i + 1], fov=fov[:, i:i + 1],
                           resolution=args.resolution, torch_dtype=torch.float16)
                      for i in range(len(angles))]
            per_frame, per_run = measure(rf, direct, frames, name, angles, args.repeats)
            _write_csv(scene_out / f"{name}_frames.csv", per_frame)
            _write_csv(scene_out / f"{name}_runs.csv", per_run)


if __name__ == "__main__":
    main()
