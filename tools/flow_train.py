#!/usr/bin/env python3
"""Train and evaluate residual FlowNet against full-resolution geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from temporal_training_data import cached_pairs, estimate_pair
from renderformer.c1.flow_warp import (
    FlowNet, coarsen_flow_depth, flow_features, reprojection_keep, save_flow_net,
)
from renderformer.hybrid.sacf_data import edge_from_depth_normal, normals_from_depth


def _nchw(tensor):
    return tensor[0].permute(0, 3, 1, 2)


def load_samples(root, names, scale, device):
    features, targets, masks, edges = [], [], [], []
    for name in names:
        scene = torch.load(root / f"{name}.pt", map_location=device, weights_only=True)
        for keyframe, frame in cached_pairs(scene):
            for src, dst in ((keyframe, frame), (frame, keyframe)):
                prior, *_ = estimate_pair(src, dst, depth_scale=scale)
                gt, back, valid, back_valid = estimate_pair(src, dst)
                keep = reprojection_keep(gt, back, valid, back_valid, dst["depth"], src["depth"], tau=1.0)
                normal = normals_from_depth(dst["depth"], dst["fov"])
                edge = edge_from_depth_normal(dst["depth"], normal)
                features.append(flow_features(
                    coarsen_flow_depth(dst["depth"], scale), coarsen_flow_depth(src["depth"], scale),
                    dst["direct"], src["direct"], dst["fov"], src["fov"], prior,
                ).cpu())
                targets.append(_nchw(gt).cpu())
                masks.append(_nchw(keep).cpu())
                edges.append((_nchw(edge) >= 0.15).cpu())
    return TensorDataset(*(torch.cat(items) for items in (features, targets, masks, edges)))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    sums = torch.zeros(6, device=device, dtype=torch.float64)
    for x, target, mask, edge in loader:
        x, target, mask, edge = (item.to(device) for item in (x, target, mask, edge))
        coarse = x[:, -2:] * x.shape[-1]
        coarse_err = (coarse - target).norm(dim=1, keepdim=True)
        learned_err = (model(x) - target).norm(dim=1, keepdim=True)
        edge_mask = edge * mask
        sums += torch.stack(((coarse_err * mask).sum(), (learned_err * mask).sum(), mask.sum(),
                             (coarse_err * edge_mask).sum(), (learned_err * edge_mask).sum(), edge_mask.sum()))
    coarse, learned, valid, edge_coarse, edge_learned, edge_count = sums.tolist()
    if not valid:
        raise RuntimeError("No valid supervision pixels in this split")
    return dict(analytic_epe=coarse / valid, learned_epe=learned / valid, valid_pixels=int(valid),
                analytic_edge_epe=edge_coarse / edge_count if edge_count else None,
                learned_edge_epe=edge_learned / edge_count if edge_count else None,
                edge_pixels=int(edge_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=Path("out/temporal_learning/frames"))
    parser.add_argument("--out", type=Path, default=Path("out/temporal_learning/flow"))
    parser.add_argument("--train", nargs="+", required=True)
    parser.add_argument("--val", nargs="+", required=True)
    parser.add_argument("--test", nargs="+", required=True)
    parser.add_argument("--depth-scale", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base", type=int, default=12)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scenes = args.train + args.val + args.test
    if len(scenes) != len(set(scenes)):
        parser.error("scene splits must be disjoint")
    if not 0 < args.depth_scale < 1 or min(args.epochs, args.batch_size, args.base) < 1:
        parser.error("depth scale must be in (0,1) and training sizes must be positive")

    torch.manual_seed(42)
    device = torch.device(args.device)
    train, val, test = (DataLoader(load_samples(args.frames, names, args.depth_scale, device),
                                  batch_size=args.batch_size, shuffle=shuffle)
                        for names, shuffle in ((args.train, True), (args.val, False), (args.test, False)))
    net = FlowNet(args.base).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(train=args.train, val=args.val, test=args.test, depth_scale=args.depth_scale, seed=42)
    history = []
    best_score = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        for x, target, mask, _ in train:
            x, target, mask = (item.to(device) for item in (x, target, mask))
            prior_err = (x[:, -2:] * x.shape[-1] - target).norm(dim=1, keepdim=True)
            weight = mask * (1.0 + prior_err.clamp(max=8.0))
            err = ((net(x) - target).square().sum(dim=1, keepdim=True) + 1e-6).sqrt()
            loss = (weight * err).sum() / weight.sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        scores = evaluate(net, val, device)
        history.append(dict(epoch=epoch, **scores))
        if scores["learned_epe"] < best_score:
            best_score = scores["learned_epe"]
            save_flow_net(net, args.out / "best.pt", dict(meta, epoch=epoch))
        print(f"[flow {epoch:02d}] validation EPE {scores['analytic_epe']:.4f} -> "
              f"{scores['learned_epe']:.4f}", flush=True)

    from renderformer.c1.flow_warp import load_flow_net

    best = load_flow_net(args.out / "best.pt", device)
    scores = evaluate(best, test, device)
    report = dict(meta, samples=dict(train=len(train.dataset), val=len(val.dataset), test=len(test.dataset)),
                  history=history, test_metrics=scores)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[flow test] {scores}", flush=True)


if __name__ == "__main__":
    main()
