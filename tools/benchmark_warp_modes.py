#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重投影模式消融 + 大转角边界（θ_hard）测量。

对应论文 3.6（大运动失败边界）与 4.5（遮挡感知 warp）。
对比三种 warp 模式：
  analytic —— 旧的过原点平面深度（历史默认）
  depth    —— I3a：真实深度溅射 + 前后向一致性 + push-pull 填洞
  flow     —— I3b 的解析光流（同一几何，用光流接口搬图）

用法：
  python tools/benchmark_warp_modes.py --selftest                  # 纯几何自检，秒级
  python tools/benchmark_warp_modes.py --h5_file tmp/c1_scenes/cbox.h5 --smoke
  python tools/benchmark_warp_modes.py --h5_file tmp/c1_scenes/cbox.h5 \
      --angles 0,5,10,15,20,25,30,35,40 --modes analytic,depth,flow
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

from renderformer.c1.depth_warp import (  # noqa: E402
    fwd_bwd_consistency,
    hole_stats,
    push_pull_fill,
    splat_depth,
    warp_image,
)
from renderformer.c1.flow_warp import (  # noqa: E402
    bidirectional_flow,
    flow_from_geometry,
    fwd_bwd_occlusion,
    reprojection_keep,
    warp_with_flow,
)
from renderformer.hybrid.sacf_data import orbit_from_camera, scene_bounds  # noqa: E402
from renderformer.utils.metrics import abs_l1  # noqa: E402
from renderformer.utils.ray_generator import RayGenerator  # noqa: E402


def scene_name(h5_path: str) -> str:
    return Path(h5_path).stem


def _tonemap_u8(x: torch.Tensor):
    """简单的 Reinhard + sRGB，用于失败案例拼图（不做色彩校准）。"""
    import numpy as np

    a = x.detach().float().cpu().numpy()
    a = a / (1.0 + a.clip(min=0.0))
    a = np.clip(a, 0.0, 1.0) ** (1.0 / 2.2)
    return (a * 255.0).astype("uint8")


def _dump_triptych(path: Path, ref: torch.Tensor, cf, pred: torch.Tensor) -> None:
    """保存 [完整 RF | CF | 当前 warp] 三联图，供论文失败案例图使用。"""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:  # pragma: no cover
        return
    parts = [_tonemap_u8(ref)]
    if cf is not None:
        parts.append(_tonemap_u8(cf))
    parts.append(_tonemap_u8(pred))
    strip = np.concatenate(parts, axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(path)


# --------------------------------------------------------------------------- #
# 自检：合成一个"墙 + 柱子"深度图，验证溅射、遮挡、填洞、光流
# --------------------------------------------------------------------------- #
def _check_flow_disocclusion() -> None:
    resolution = 80
    keyframe = torch.eye(4).reshape(1, 1, 4, 4)
    current = keyframe.clone()
    current[..., 0, 3] = 0.5
    fov = torch.tensor([[[45.0]]])
    rays = RayGenerator()

    def render_depth(pose):
        origin, direction = rays(pose, fov.deg2rad(), resolution)
        origin = origin[:, :, None, None, :]
        foreground = -2.0 / direction[..., 2:3]
        background = -5.0 / direction[..., 2:3]
        strip = (origin[..., :1] + foreground * direction[..., :1]).abs() < 0.2
        return torch.where(strip, foreground, background), origin + background * direction

    dst, world = render_depth(current)
    src, _ = render_depth(keyframe)
    flow, backward, valid, back_valid = bidirectional_flow(
        dst, src, None, None, current, fov, keyframe, fov,
    )
    keep = reprojection_keep(flow, backward, valid, back_valid, dst, src, tau=2.0).bool()
    # Select test regions away from the foreground strip's sampling boundary.
    newly_visible = (dst > 4) & (world[..., :1].abs() * (2.0 / 5.0) < 0.15) & valid.bool()
    shared = (dst > 4) & (world[..., :1].abs() > 0.8) & valid.bool()
    assert newly_visible.any() and shared.any()
    assert not keep[newly_visible].any(), "Newly exposed background must reject history"
    assert keep[shared].float().mean() > 0.95, "Shared background should retain history"
    print(f"[selftest] flow rejected {int(newly_visible.sum())} newly exposed pixels, "
          f"retained {int(keep[shared].sum())}/{int(shared.sum())} shared background pixels")


def _selftest() -> int:
    torch.manual_seed(0)
    _check_flow_disocclusion()
    b, n, h = 1, 1, 64
    base = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -2.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    c2w, fov = orbit_from_camera(base, torch.tensor([40.0]), torch.zeros(3), [0.0, 12.0])
    c2w0, fov0, c2w1, fov1 = c2w[:, :1], fov[:, :1], c2w[:, 1:], fov[:, 1:]

    # 深度图：远处墙 5.0，中间一根柱子 2.0（宽 16 px）
    depth = torch.full((b, n, h, h, 1), 5.0)
    depth[:, :, :, 24:40] = 2.0
    img = depth.repeat(1, 1, 1, 1, 3) * 0.2

    depth_dst, hit = splat_depth(depth, c2w0, fov0, c2w1, fov1)
    assert depth_dst.shape == depth.shape and hit.shape == depth.shape
    assert hit.mean() > 0.5, f"命中率过低 {float(hit.mean()):.3f}"

    occ, ratio = fwd_bwd_consistency(depth_dst, depth, c2w0, fov0, c2w1, fov1, tau=0.02)
    assert occ.shape == depth.shape
    # 相机右移 → 柱子左侧出现遮挡暴露，occ 应集中在柱子边缘附近
    assert float(occ.mean()) > 0.0

    warped, valid = warp_image(img, depth_dst, depth, c2w0, fov0, c2w1, fov1)
    assert torch.isfinite(warped).all()

    keep = valid * (1.0 - occ)
    st = hole_stats(keep)
    assert 0.0 <= st["hole_ratio"] <= 1.0

    filled = push_pull_fill(warped, keep.clamp(0, 1))
    assert filled.shape == warped.shape and torch.isfinite(filled).all()
    # 洞区应被填上非零值（不再是 0）
    holes = (keep < 0.5).expand_as(filled)
    if bool(holes.any()):
        assert float(filled[holes].abs().mean()) > 0.0

    flow, fvalid = flow_from_geometry(depth, c2w0, fov0, c2w1, fov1)
    assert flow.shape == (b, n, h, h, 2)
    warped2, v2 = warp_with_flow(img, flow)
    assert warped2.shape == img.shape

    flow_bwd, _ = flow_from_geometry(
        depth_dst, c2w1, fov1, c2w0, fov0
    )
    occ2, r2 = fwd_bwd_occlusion(flow, flow_bwd, tau=1.0)
    assert occ2.shape == (b, n, h, h, 1)

    print(
        f"[selftest] 几何 warp 链路通过：hit={float(hit.mean()):.3f} "
        f"occ={float(occ.mean()):.3f} hole={st['hole_ratio']:.3f} flow_valid={float(fvalid.mean()):.3f}"
    )

    # 管线集成：三种 warp_mode 都必须能跑通（不需要 RF 权重，纯 CPU）
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline

    class _DummyRF:  # PrunedIndirectPipeline 只用到 .device
        device = torch.device("cpu")

    dep = torch.full((b, n, h, h, 1), 3.0)
    dep[:, :, :, h // 3 : 2 * h // 3] = 1.5
    im = dep.repeat(1, 1, 1, 1, 3) * 0.3
    for mode in ("analytic", "depth", "flow"):
        pipe = PrunedIndirectPipeline(
            _DummyRF(), direct_mode="stub", warp_mode=mode, quality_lock=True
        )
        pipe._i_buffer = im.clone()
        pipe._d_buffer = torch.zeros_like(im)
        pipe._fused_buffer = im.clone()
        pipe._depth_buffer = dep
        pipe._c2w_buffer = c2w0
        pipe._fov_buffer = fov0
        meta: Dict = {}
        if mode == "flow":
            pipe._run_depth = lambda *args: (dep, 0.0)
            fused, _d, _ind, retry = pipe._skip_reproject_flow(
                None, None, None, None, c2w1, fov1, h, meta
            )
        else:
            fused, _d, _ind, retry = pipe._skip_reproject(c2w1, fov1, meta)
        assert torch.isfinite(fused).all(), f"{mode} 输出非有限"
        assert fused.shape == im.shape, f"{mode} 形状 {fused.shape}"
        print(
            f"[selftest] pipeline {mode:<8} hole={meta['hole_ratio']:.3f} "
            f"occ={meta.get('occ_ratio', 0.0):.3f} retry={retry} "
            f"{meta['reproject_ms']:.1f} ms"
        )
        if mode == "flow":
            pipe._run_depth = lambda *args: (torch.zeros_like(dep), 0.0)
            fused, _, indirect, retry = pipe._skip_reproject_flow(
                None, None, None, None, c2w0, fov0, h, {}
            )
            assert retry, "当前帧缺少深度时应触发刷新"
            assert not fused.any() and not indirect.any(), "无效历史采样应被清除"
    print("[selftest] 三种 warp_mode 的管线集成均通过")
    return 0


# --------------------------------------------------------------------------- #
# 真跑：单次刷新 + 单次跳过，测大转角下的 warp 误差
# --------------------------------------------------------------------------- #
def _load_scene(h5_path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """加载场景并补 batch 维（RF 管线要求 [B,T,...]）。"""
    from renderformer.hybrid.data_loader import add_batch_dim, load_h5_scene

    data = add_batch_dim(load_h5_scene(h5_path), device)
    return data


def _run(args) -> int:
    from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
    from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    scene = _load_scene(args.h5_file, device)
    tris, tex, vn = scene["triangles"], scene["texture"], scene["vn"]
    mask = scene["mask"]
    center, radius = scene_bounds(tris)

    print(f"[warp] 加载 RF {args.model_id}")
    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    direct = create_runtime_direct_renderer(backend=args.backend)

    angles = [float(a) for a in args.angles.split(",") if a.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    rows: List[Dict[str, float]] = []
    from renderformer.cache.vi_cache import ViewIndependentCache

    for deg in angles:
        c2w, fov = orbit_from_camera(
            scene["c2w"], scene["fov"], center, [0.0, deg], device=device
        )
        # 参照：目标视角的完整 RF
        with torch.no_grad():
            ref, _ = rf.render(
                triangles=tris, texture=tex, mask=mask, vn=vn,
                c2w=c2w[:, 1:], fov=fov[:, 1:], resolution=args.resolution,
                torch_dtype=dtype, return_vi_cache_info=True,
            )
        ref = ref.float()

        # 参照 2：CF（帧 0 预热 VI 缓存，帧 1 只跑 VD）
        cf_ref = None
        if args.with_cf:
            cache = ViewIndependentCache(2)
            with torch.no_grad():
                rf.render(triangles=tris, texture=tex, mask=mask, vn=vn,
                          c2w=c2w[:, :1], fov=fov[:, :1], resolution=args.resolution,
                          torch_dtype=dtype, vi_cache=cache, return_vi_cache_info=True)
                cf_ref, _ = rf.render(triangles=tris, texture=tex, mask=mask, vn=vn,
                                      c2w=c2w[:, 1:], fov=fov[:, 1:], resolution=args.resolution,
                                      torch_dtype=dtype, vi_cache=cache, return_vi_cache_info=True)
            cf_ref = cf_ref.float()

        for mode in modes:
            pipe = PrunedIndirectPipeline(
                rf, refresh_every=999, max_camera_rot_deg=180.0,
                direct_mode="stub", view_follow="reproject", quality_lock=True,
                depth_mode="raycast", warp_mode=mode, occ_fill="push_pull",
                direct_renderer=direct,
            )
            t0 = time.perf_counter()
            pipe.render(tris, tex, mask, vn, c2w[:, :1], fov[:, :1], args.resolution, dtype)
            out = pipe.render(tris, tex, mask, vn, c2w[:, 1:], fov[:, 1:], args.resolution, dtype)
            ms = (time.perf_counter() - t0) * 1000.0
            e = float(abs_l1(out.hdr_fused, ref).mean())
            e_cf = float(abs_l1(out.hdr_fused, cf_ref).mean()) if cf_ref is not None else float("nan")
            rows.append(
                {
                    "angle_deg": deg,
                    "mode": mode,
                    "absL1": e,
                    "absL1_vs_cf": e_cf,
                    "refresh": float(out.refreshed),
                    "occ_ratio": float(out.meta.get("occ_ratio", 0.0)),
                    "hole_ratio": float(out.meta.get("hole_ratio", 0.0)),
                    "ms": ms,
                }
            )
            print(f"[warp] θ={deg:5.1f}°  {mode:<8} absL1(RF)={e:.5f}  "
                  f"absL1(CF)={e_cf:.5f}  occ={rows[-1]['occ_ratio']:.3f}  {ms:.0f} ms")

            if args.dump_images:
                _dump_triptych(
                    Path(args.out) / "images" / f"{scene_name(args.h5_file)}_a{int(deg):02d}_{mode}.png",
                    ref[0, 0], cf_ref[0, 0] if cf_ref is not None else None, out.hdr_fused[0, 0],
                )

    # 打印表
    print("\n| θ(°) | mode | absL1(RF) | absL1(CF) | 过闸门(0.08) | occ |")
    print("|---:|---|---:|---:|:--:|---:|")
    for r in rows:
        cf_txt = f"{r['absL1_vs_cf']:.5f}" if r.get("absL1_vs_cf") == r.get("absL1_vs_cf") else "-"
        print(
            f"| {r['angle_deg']:.0f} | {r['mode']} | {r['absL1']:.5f} | {cf_txt} | "
            f"{'PASS' if r['absL1'] < 0.08 else 'FAIL'} | {r['occ_ratio']:.3f} |"
        )

    # θ_hard：各模式下仍满足 absL1 < 0.08 的最大转角
    summary: Dict[str, float] = {}
    for mode in modes:
        ok = [r["angle_deg"] for r in rows if r["mode"] == mode and r["absL1"] < 0.08]
        summary[mode] = max(ok) if ok else 0.0
    print("\nθ_hard（absL1<0.08 的最大转角）:", {k: f"{v:.0f}°" for k, v in summary.items()})

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "warp_modes.json", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "theta_hard": summary, "h5": args.h5_file}, f, indent=2)
    print(f"[warp] 写出 {out_dir/'warp_modes.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="重投影模式消融与大转角边界")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--h5_file", type=str, default="tmp/c1_scenes/cbox.h5")
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--angles", type=str, default="0,5,10,15,20,25,30,35,40")
    ap.add_argument("--modes", type=str, default="analytic,depth,flow")
    ap.add_argument("--fov_deg", type=float, default=37.5)
    ap.add_argument("--elevation_deg", type=float, default=15.0)
    ap.add_argument("--distance_scale", type=float, default=2.6)
    ap.add_argument("--backend", type=str, default="auto")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", type=str, default="out/warp_modes")
    ap.add_argument("--smoke", action="store_true", help="只跑 2 个角度")
    ap.add_argument("--with_cf", action="store_true", help="同时算相对 CF 的 absL1（VI 缓存口径）")
    ap.add_argument("--dump_images", action="store_true", help="保存 [RF|CF|warp] 三联图")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.smoke:
        args.angles = "0,20"
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
