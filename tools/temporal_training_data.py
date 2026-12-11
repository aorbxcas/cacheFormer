#!/usr/bin/env python3
"""Render scene-disjoint training frames and prepare SACF skip-frame samples."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.c1.depth_warp import fill_holes
from renderformer.c1.flow_warp import (
    bidirectional_flow, load_flow_net, reprojection_keep, warp_with_flow,
)
from renderformer.hybrid.sacf_data import (
    alpha_target, edge_from_depth_normal, normals_from_depth, orbit_from_camera,
    pack_features, save_sample, scene_bounds,
)


def training_angles():
    # Alternating offsets within each three-frame block expose two skip offsets.
    return [anchor + offset for j, anchor in enumerate(range(-20, 25, 4))
            for offset in (0, (-1) ** j * (2 + j % 5), (-1) ** j * (5 + j % 9))]


def cached_pairs(scene):
    for dst in range(1, len(scene["frames"])):
        src = dst - dst % 3
        if src != dst:
            yield scene["frames"][src], scene["frames"][dst]


def estimate_pair(src, dst, *, net=None, depth_scale=1.0):
    return bidirectional_flow(dst["depth"], src["depth"], dst["direct"], src["direct"],
                              dst["c2w"], dst["fov"], src["c2w"], src["fov"],
                              net=net, depth_scale=depth_scale)


@torch.inference_mode()
def render_scenes(args, device):
    os.environ.setdefault("ATTN_IMPL", "sdpa")
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model).to(device)
    direct = create_runtime_direct_renderer(backend="lite")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.scenes:
        scene = add_batch_dim(load_h5_scene(args.h5_dir / f"{name}.h5"), device)
        geometry = {key: scene[key] for key in ("triangles", "texture", "vn", "mask")}
        center, _ = scene_bounds(scene["triangles"])
        angles = training_angles()
        cameras, fields = orbit_from_camera(scene["c2w"], scene["fov"], center, angles, device=device)
        frames = []
        from renderformer.cache.vi_cache import ViewIndependentCache
        cache = ViewIndependentCache(1)
        for c2w, fov in zip(cameras.split(1, dim=1), fields.split(1, dim=1), strict=True):
            ref = rf.render(**geometry, c2w=c2w, fov=fov, resolution=args.resolution,
                            torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                            vi_cache=cache).float()
            color, depth = direct.render(geometry["triangles"], geometry["texture"], geometry["vn"],
                                         geometry["mask"], c2w, fov, args.resolution)
            frame = dict(ref=ref, direct=color.float(), depth=depth.float(), c2w=c2w, fov=fov)
            if any(not bool(torch.isfinite(value).all()) for value in frame.values()):
                raise RuntimeError(f"Non-finite training frame in {name}")
            frames.append({key: value.cpu() for key, value in frame.items()})
        path = args.out / f"{name}.pt"
        staging = path.with_suffix(".tmp")
        torch.save(dict(frames=frames, angles=angles, model=args.model, resolution=args.resolution), staging)
        staging.replace(path)
        print(f"[frames] {name}: {len(frames)} frames -> {path}", flush=True)


@torch.inference_mode()
def write_sacf(args, device):
    net = load_flow_net(args.flow_checkpoint, device) if args.flow_checkpoint else None
    for name in args.scenes:
        scene = torch.load(args.frames / f"{name}.pt", map_location=device, weights_only=True)
        for i, (src, dst) in enumerate(cached_pairs(scene)):
            # Include geometry and learned warps so one SACF checkpoint can be ablated with either.
            for suffix, model in [("geometry", None), ("learned", net)][:1 if net is None else 2]:
                flow, backward, valid, back_valid = estimate_pair(
                    src, dst, net=model, depth_scale=args.flow_depth_scale,
                )
                keep = reprojection_keep(flow, backward, valid, back_valid, dst["depth"],
                                         src["depth"], tau=args.flow_occ_tau)
                if float(keep.mean()) == 0.0:
                    continue
                indirect = (src["ref"] - src["direct"]).clamp_min(0)
                warped, _ = warp_with_flow(indirect, flow)
                warped = fill_holes(torch.where(keep.bool(), warped, 0.0), keep)
                normal = normals_from_depth(dst["depth"], dst["fov"])
                motion = torch.where(keep.bool(), flow, 0.0)
                features = pack_features(dst["depth"], normal, motion, warped)
                target = (dst["ref"] - dst["direct"]).clamp_min(0)
                packed = dict(features=features, direct=dst["direct"], i_warp=warped,
                              i_true=target, ref=dst["ref"], alpha_lbl=alpha_target(warped, target),
                              edge=edge_from_depth_normal(dst["depth"], normal))
                save_sample(args.out / name / f"{i:04d}_{suffix}.npz",
                            **{key: value[0, 0] for key, value in packed.items()})
        print(f"[sacf-data] {name} -> {args.out / name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("frames", "sacf"))
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="tmp/ablation_verified")
    parser.add_argument("--h5-dir", type=Path, default=Path("tmp/c1_scenes"))
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--frames", type=Path, default=Path("out/temporal_learning/frames"))
    parser.add_argument("--flow-checkpoint", type=Path)
    parser.add_argument("--flow-depth-scale", type=float, default=0.5)
    parser.add_argument("--flow-occ-tau", type=float, default=2.0)
    args = parser.parse_args()
    if args.resolution < 32 or args.resolution % 8:
        parser.error("resolution must be at least 32 and divisible by 8")
    if not 0 < args.flow_depth_scale <= 1 or not math.isfinite(args.flow_occ_tau) or args.flow_occ_tau <= 0:
        parser.error("expected depth scale in (0,1] and a positive flow consistency threshold")
    device = torch.device(args.device)
    if args.stage == "frames":
        render_scenes(args, device)
    else:
        write_sacf(args, device)


if __name__ == "__main__":
    main()
