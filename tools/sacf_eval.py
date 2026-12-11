#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SACF 评测：全局标量 α / 启发式 α / 学习式 α 三方对比。

数据用 tools/sacf_build_dataset.py 产出的样本（不重新跑 RF），因此 CPU 也能评。

用法：
  python tools/sacf_eval.py --selftest
  python tools/sacf_eval.py --data_dir data/sacf/cbox --checkpoint checkpoints/sacf/best.pt
  python tools/sacf_eval.py --data_dir data/sacf/cbox --dry-run      # 随机权重冒烟
  python tools/sacf_eval.py --bench --resolution 256                 # 延迟测试
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.hybrid.confidence import ConfidenceMap  # noqa: E402
from renderformer.hybrid.sacf import SACFConfidence, SACFNet, load_sacf  # noqa: E402
from renderformer.hybrid.sacf_data import SACFDataset  # noqa: E402
from renderformer.utils.metrics import abs_l1, summarize  # noqa: E402

DEPTH_SCALE = 20.0  # 与 sacf_data.pack_features 保持一致


def _as5(x: torch.Tensor) -> torch.Tensor:
    """[C,H,W] → [1,1,H,W,C]。"""
    return x.permute(1, 2, 0).unsqueeze(0).unsqueeze(0).contiguous()


def _fuse(direct: torch.Tensor, i_warp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    if alpha.dim() == direct.dim() - 1:
        alpha = alpha.unsqueeze(-1)
    return direct + alpha * i_warp


def _alpha_stats(alpha: torch.Tensor) -> str:
    a = alpha.detach().flatten()
    return f"mean={a.mean():.3f} p10={torch.quantile(a,0.1):.3f} p90={torch.quantile(a,0.9):.3f}"


def _run_dataset(
    data_dir: List[str],
    checkpoint: str | None,
    temporal_beta: float,
    limit: int,
    dump_alpha: bool,
    out_dir: Path,
) -> int:
    ds = SACFDataset(data_dir)
    n = min(len(ds), limit) if limit > 0 else len(ds)
    print(f"[sacf-eval] 样本 {len(ds)} 个，评测前 {n} 个")

    sacf = (
        load_sacf(checkpoint, temporal_beta=temporal_beta)
        if checkpoint
        else SACFConfidence(net=SACFNet(), temporal_beta=temporal_beta)
    )
    if not checkpoint:
        print("[warn] 未给 --checkpoint，SACF 使用随机初始化（只验证链路）")
    heur = ConfidenceMap()

    rows: Dict[str, List[float]] = {
        "alpha=1.0": [],
        "alpha=0.75": [],
        "alpha=0.5": [],
        "alpha=0.25": [],
        "heuristic(H3)": [],
        "sacf": [],
        "sacf+temporal": [],
        "oracle(i_true)": [],
    }
    prev_alpha = None
    alpha_png = None
    for i in range(n):
        item = ds[i]
        direct = _as5(item.direct)
        i_warp = _as5(item.i_warp)
        ref = _as5(item.ref)
        depth = (_as5(item.features[0:1]) * DEPTH_SCALE).contiguous()
        feats = _as5(item.features)

        for a in (1.0, 0.75, 0.5, 0.25):
            alpha = torch.full_like(direct, a)
            rows[f"alpha={a}"].append(float(abs_l1(_fuse(direct, i_warp, alpha), ref).mean()))

        h_alpha, _ = heur.compute(ref, direct, depth)
        rows["heuristic(H3)"].append(float(abs_l1(_fuse(direct, i_warp, h_alpha), ref).mean()))

        s_alpha, _ = sacf.compute(ref, direct, depth, prev_alpha, features=feats)
        rows["sacf"].append(float(abs_l1(_fuse(direct, i_warp, s_alpha), ref).mean()))
        st_alpha, _ = sacf.compute(ref, direct, depth, prev_alpha, features=feats)
        rows["sacf+temporal"].append(float(abs_l1(_fuse(direct, i_warp, st_alpha), ref).mean()))
        prev_alpha = st_alpha.detach()

        # 理想 α（逐像素最小二乘最优），作为不可实现的上界参考：
        #   α* = clip( <I_warp, ref−D> / <I_warp, I_warp> , 0, 1 )
        iw = i_warp
        target = (ref - direct).clamp_min(0.0)
        num = (iw * target).sum(dim=-1, keepdim=True)
        den = (iw * iw).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        oracle = (num / den).clamp(0.0, 1.0)
        rows["oracle(i_true)"].append(float(abs_l1(_fuse(direct, i_warp, oracle), ref).mean()))

        if dump_alpha and alpha_png is None:
            alpha_png = s_alpha

    print(f"\n{'策略':<18}{'absL1 mean':>12}{'median':>10}{'p95':>10}")
    print("-" * 52)
    summary = {}
    for k, v in rows.items():
        if not v:
            continue
        s = summarize(v)
        summary[k] = s
        print(f"{k:<18}{s['mean']:>12.5f}{s['median']:>10.5f}{s['p95']:>10.5f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {k: {kk: vv for kk, vv in v.items()} for k, v in summary.items()}
    import json

    report["_meta"] = {
        "data_dir": data_dir,
        "checkpoint": checkpoint or "random-init",
        "temporal_beta": temporal_beta,
        "samples": n,
        "note": "absL1 为相对 RF 完整输出（伪 GT）；oracle 为上界参考，不可实现",
    }
    with open(out_dir / "sacf_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[sacf-eval] 写出 {out_dir/'sacf_eval.json'}")

    if alpha_png is not None:
        try:
            from PIL import Image
            import numpy as np

            a = alpha_png[0, 0, ..., 0].detach().cpu().numpy()
            Image.fromarray((a * 255).astype(np.uint8)).save(out_dir / "alpha_map.png")
            print(f"[sacf-eval] 写出 {out_dir/'alpha_map.png'}")
        except ImportError:  # pragma: no cover
            pass
    return 0


def _bench(resolution: int, device: str, runs: int = 20) -> int:
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    net = SACFNet().to(dev).eval()
    x = torch.randn(1, 11, resolution, resolution, device=dev)
    with torch.no_grad():
        for _ in range(3):
            net(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            net(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"[bench] SACFNet @ {resolution}x{resolution} on {dev}: {ms:.2f} ms/call "
          f"({runs} 次均值)")
    print("[bench] 目标 < 5 ms @256x256（CPU 会明显慢于 GPU）")
    return 0


def _selftest() -> int:
    torch.manual_seed(0)
    net = SACFNet()
    c = SACFConfidence(net=net)
    b, n, h = 1, 1, 32
    ref = torch.rand(b, n, h, h, 3)
    direct = ref * 0.4
    depth = torch.rand(b, n, h, h, 1) * 3 + 1
    feats = torch.rand(b, n, h, h, 11)
    alpha, info = c.compute(ref, direct, depth, None, features=feats)
    assert alpha.shape == (b, n, h, h, 1), alpha.shape
    assert 0 <= alpha.min() <= alpha.max() <= 1
    assert info["features_partial"] == 0.0
    # 无特征 → 退化到启发式，不应崩
    a2, info2 = c.compute(ref, direct, depth)
    assert info2["features_partial"] == 1.0
    assert a2.shape[-1] == 1
    print("[selftest] SACFConfidence 接口与退化路径通过")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="SACF 三方对比评测")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data_dir", type=str, nargs="+", default=None)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--temporal_beta", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="只评前 N 个样本（0=全部）")
    ap.add_argument("--dry-run", action="store_true", help="随机权重，只验证链路")
    ap.add_argument("--dump-alpha", action="store_true")
    ap.add_argument("--out", type=str, default="out/sacf_eval")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.bench:
        return _bench(args.resolution, args.device)
    if not args.data_dir:
        ap.error("--data_dir 必填（或 --selftest / --bench）")
    return _run_dataset(
        args.data_dir,
        None if args.dry_run else args.checkpoint,
        args.temporal_beta,
        args.limit,
        args.dump_alpha,
        Path(args.out),
    )


if __name__ == "__main__":
    raise SystemExit(main())
