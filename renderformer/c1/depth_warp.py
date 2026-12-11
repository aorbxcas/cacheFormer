# -*- coding: utf-8 -*-
"""I3a：几何正确的深度重投影 + 遮挡判据 + 空洞填充（无需训练）。

背景（论文 4.5.1）：
  现有 L1 用 `analytic_plane_depth`（过原点、法线朝相机的平面）当深度，等于假设
  "场景是一块平板"。相机一转，遮挡关系变了但深度没变，于是大片区域被错切；
  更糟的是，为了让深度一致性判据不误判，`pruned_pipeline.py` 把 `z_tol` 写死成 -1，
  等于**把遮挡检测整个关掉**。

本模块提供三步替代：
  1. `splat_depth`       —— 用真实深度缓冲前向溅射到目标视角，得到目标视角深度与命中掩码；
  2. `fwd_bwd_consistency` —— 前后向一致性：目标视角的点投回源视角后，深度是否对得上；
  3. `push_pull_fill`    —— 用金字塔 push-pull 填洞（比 3×3 膨胀 ×3 更平滑，且不糊大洞）。

这些都是纯几何运算，不需要网络、不需要训练数据，可以立刻和 analytic 路径做消融。
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from renderformer.utils.ray_generator import RayGenerator

__all__ = [
    "splat_depth",
    "fwd_bwd_consistency",
    "push_pull_fill",
    "dilate_fill",
    "fill_holes",
    "hole_stats",
    "warp_image",
]

_ray_gen = RayGenerator()


def _ensure_fov(fov: torch.Tensor) -> torch.Tensor:
    return fov.unsqueeze(-1) if fov.dim() == 2 else fov


@torch.no_grad()
def splat_depth(
    depth_src: torch.Tensor,
    c2w_src: torch.Tensor,
    fov_src: torch.Tensor,
    c2w_dst: torch.Tensor,
    fov_dst: torch.Tensor,
    *,
    z_eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """把源视角深度前向溅射到目标视角（z-buffer，最近者胜）。

    Returns:
        depth_dst: [B,N,H,W,1] 目标视角视线距离；空洞填 0
        hit:       [B,N,H,W,1] 是否被命中（1=有效）
    与 `reproject.warp_depth_forward` 的区别：**不用解析平面填洞**，保留空洞信号。
    """
    if depth_src.dim() != 5:
        raise ValueError("depth_src 需为 [B,N,H,W,1]")
    b, n, h, w, _ = depth_src.shape
    device = depth_src.device
    depth_f = depth_src.float().clamp_min(0.0)

    rays_o, rays_d = _ray_gen(c2w_src.float(), torch.deg2rad(_ensure_fov(fov_src.float())), h)
    pts = rays_o[:, :, None, None, :] + rays_d * depth_f

    w2c = torch.linalg.inv(c2w_dst.float())
    R, t = w2c[..., :3, :3], w2c[..., :3, 3]
    pc = torch.einsum("bnij,bnhwj->bnhwi", R, pts) + t[:, :, None, None, :]
    z = (-pc[..., 2:3]).clamp_min(z_eps)

    fov_d = _ensure_fov(fov_dst.float())
    fy = fov_d[..., 0] if fov_d.dim() == 3 else fov_d
    f = ((h / 2.0) / torch.tan(0.5 * torch.deg2rad(fy)))[:, :, None, None, None]
    u = pc[..., 0:1] / z * f + (w / 2.0)
    v = -pc[..., 1:2] / z * f + (h / 2.0)
    ui = torch.floor(u[..., 0]).long()
    vi = torch.floor(v[..., 0]).long()

    # 目标视角的视线距离（世界点到目标相机原点）
    rays_o_d, _ = _ray_gen(c2w_dst.float(), torch.deg2rad(_ensure_fov(fov_dst.float())), h)
    t_dst = (pts - rays_o_d[:, :, None, None, :]).norm(dim=-1, keepdim=True)

    valid = (
        (depth_f[..., 0] > z_eps)
        & (pc[..., 2] < 0)
        & (ui >= 0)
        & (ui < w)
        & (vi >= 0)
        & (vi < h)
    )
    out = torch.zeros((b, n, h, w, 1), device=device, dtype=torch.float32)
    n_pix = h * w
    for bi in range(b):
        for ni in range(n):
            m = valid[bi, ni].reshape(-1)
            if not bool(m.any()):
                continue
            ui_f = ui[bi, ni].reshape(-1)[m]
            vi_f = vi[bi, ni].reshape(-1)[m]
            zz = z[bi, ni, ..., 0].reshape(-1)[m]
            td = t_dst[bi, ni, ..., 0].reshape(-1)[m]
            flat = (vi_f * w + ui_f).clamp(0, n_pix - 1)
            zimg = torch.full((n_pix,), float("inf"), device=device, dtype=torch.float32)
            zimg.scatter_reduce_(0, flat, zz, reduce="amin", include_self=True)
            keep = zz <= zimg[flat] + 1e-5
            acc = torch.full((n_pix,), float("inf"), device=device, dtype=torch.float32)
            acc.scatter_reduce_(0, flat[keep], td[keep], reduce="amin", include_self=True)
            hit = torch.isfinite(acc) & (acc < 1e20)
            out[bi, ni, ..., 0] = torch.where(hit, acc, torch.zeros_like(acc)).view(h, w)
    return out, (out > z_eps).float()


@torch.no_grad()
def fwd_bwd_consistency(
    depth_dst: torch.Tensor,
    depth_src: torch.Tensor,
    c2w_src: torch.Tensor,
    fov_src: torch.Tensor,
    c2w_dst: torch.Tensor,
    fov_dst: torch.Tensor,
    *,
    tau: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """前向-后向一致性：目标视角的点投回源视角，深度对不上即判为遮挡/暴露。

    Returns:
        occ:   [B,N,H,W,1] 1=不可靠（遮挡、越界、对不上）
        ratio: [B] 每张图的遮挡比例
    """
    b, n, h, w, _ = depth_dst.shape
    device = depth_dst.device
    rays_o, rays_d = _ray_gen(c2w_dst.float(), torch.deg2rad(_ensure_fov(fov_dst.float())), h)
    pts = rays_o[:, :, None, None, :] + rays_d * depth_dst.float()

    w2c = torch.linalg.inv(c2w_src.float())
    R, t = w2c[..., :3, :3], w2c[..., :3, 3]
    pc = torch.einsum("bnij,bnhwj->bnhwi", R, pts) + t[:, :, None, None, :]
    z = (-pc[..., 2:3]).clamp_min(1e-4)
    fov_s = _ensure_fov(fov_src.float())
    fy = fov_s[..., 0] if fov_s.dim() == 3 else fov_s
    f = ((h / 2.0) / torch.tan(0.5 * torch.deg2rad(fy)))[:, :, None, None, None]
    u = pc[..., 0:1] / z * f + (w / 2.0)
    v = -pc[..., 1:2] / z * f + (h / 2.0)

    # 归一化到 [-1,1] 供 grid_sample
    gx = (u / (w - 1)) * 2.0 - 1.0
    gy = (v / (h - 1)) * 2.0 - 1.0
    grid = torch.cat([gx, gy], dim=-1).reshape(b, n, h, w, 2)
    sampled = F.grid_sample(
        depth_src.float().reshape(b * n, h, w, 1).permute(0, 3, 1, 2),
        grid.reshape(b * n, h, w, 2),
        mode="nearest",
        align_corners=True,
    ).reshape(b, n, 1, h, w).permute(0, 1, 3, 4, 2)

    # 期望深度：世界点到源相机的视线距离
    rays_o_s, _ = _ray_gen(c2w_src.float(), torch.deg2rad(_ensure_fov(fov_src.float())), h)
    z_exp = (pts - rays_o_s[:, :, None, None, :]).norm(dim=-1, keepdim=True)
    rel = (sampled - z_exp).abs() / z_exp.clamp_min(1e-4)

    out_of_frame = (u < 0) | (u > w - 1) | (v < 0) | (v > h - 1)
    missing = depth_dst <= 1e-4
    occ = ((rel > tau) | out_of_frame | missing).float()
    ratio = occ.flatten(1).mean(dim=1)
    return occ, ratio


@torch.no_grad()
def push_pull_fill(x: torch.Tensor, mask: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """push-pull 金字塔填洞。

    Args:
        x:    [B,N,H,W,C] 图像（mask=1 的像素有效）
        mask: [B,N,H,W,1] 有效掩码
    Returns:
        填好的图像，形状同 x（无洞区域保持原值）
    """
    if x.dim() != 5:
        raise ValueError("x 需为 [B,N,H,W,C]")
    b, n, h, w, c = x.shape
    xx = x.float().permute(0, 1, 4, 2, 3).reshape(b * n, c, h, w)
    mm = mask.float().permute(0, 1, 4, 2, 3).reshape(b * n, 1, h, w)
    xx0, mm0 = xx, mm

    pyr = [(xx * mm, mm)]
    for _ in range(max(1, int(levels))):
        px, pm = pyr[-1]
        px = F.avg_pool2d(px, 2, stride=2, count_include_pad=False)
        pm = F.avg_pool2d(pm, 2, stride=2, count_include_pad=False)
        pyr.append((px, pm))

    filled = pyr[-1][0] / pyr[-1][1].clamp_min(1e-6)
    for lv in range(len(pyr) - 2, -1, -1):
        px, pm = pyr[lv]
        up = F.interpolate(filled, size=px.shape[-2:], mode="bilinear", align_corners=False)
        known = pm > 1e-6
        filled = torch.where(known.expand_as(px), px / pm.clamp_min(1e-6), up)

    out = torch.where(mm0.expand_as(xx0) > 0.5, xx0, filled)
    return out.reshape(b, n, c, h, w).permute(0, 1, 3, 4, 2)


@torch.no_grad()
def dilate_fill(x: torch.Tensor, mask: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """小半径膨胀填洞（与旧实现同思路，仅作为 push-pull 的对照）。"""
    if x.dim() != 5:
        raise ValueError("x 需为 [B,N,H,W,C]")
    b, n, h, w, c = x.shape
    xx = x.float().permute(0, 1, 4, 2, 3).reshape(b * n, c, h, w)
    mm = mask.float().permute(0, 1, 4, 2, 3).reshape(b * n, 1, h, w)
    out, wgt = xx * mm, mm
    for _ in range(max(0, int(iters))):
        nb = F.avg_pool2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        nw = F.avg_pool2d(F.pad(wgt, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        gain = (nw > 1e-6) & (wgt <= 1e-6)
        out = torch.where(gain.expand_as(out), nb / nw.clamp_min(1e-6), out)
        wgt = torch.where(gain, torch.ones_like(wgt), wgt)
    out = torch.where(mm.expand_as(xx) > 0.5, xx, out)
    return out.reshape(b, n, c, h, w).permute(0, 1, 3, 4, 2)


def fill_holes(
    x: torch.Tensor,
    valid: torch.Tensor,
    method: str = "push_pull",
    iters: int = 3,
) -> torch.Tensor:
    """按方法填洞：none | dilate | push_pull。"""
    method = (method or "none").lower()
    if method == "none":
        return x
    if method == "dilate":
        return dilate_fill(x, valid, iters=iters)
    if method == "push_pull":
        return push_pull_fill(x, valid)
    raise ValueError(f"未知填洞方法: {method}")


@torch.no_grad()
def warp_image(x: torch.Tensor, depth_dst: torch.Tensor, depth_src: torch.Tensor,
               c2w_src: torch.Tensor, fov_src: torch.Tensor,
               c2w_dst: torch.Tensor, fov_dst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """按真实深度把图像从源视角搬到目标视角（逆向采样）。

    与 `reproject.reproject_inverse_bilinear` 的区别：这里显式返回有效掩码，
    便于上层做遮挡处理与填洞（旧实现内部就把 mask 丢了）。
    """
    b, n, h, w, c = x.shape
    device = x.device
    rays_o, rays_d = _ray_gen(c2w_dst.float(), torch.deg2rad(_ensure_fov(fov_dst.float())), h)
    pts = rays_o[:, :, None, None, :] + rays_d * depth_dst.float()
    w2c = torch.linalg.inv(c2w_src.float())
    R, t = w2c[..., :3, :3], w2c[..., :3, 3]
    pc = torch.einsum("bnij,bnhwj->bnhwi", R, pts) + t[:, :, None, None, :]
    z = (-pc[..., 2:3]).clamp_min(1e-4)
    fov_s = _ensure_fov(fov_src.float())
    fy = fov_s[..., 0] if fov_s.dim() == 3 else fov_s
    f = ((h / 2.0) / torch.tan(0.5 * torch.deg2rad(fy)))[:, :, None, None, None]
    u = pc[..., 0:1] / z * f + (w / 2.0)
    v = -pc[..., 1:2] / z * f + (h / 2.0)
    gx = (u / (w - 1)) * 2.0 - 1.0
    gy = (v / (h - 1)) * 2.0 - 1.0
    grid = torch.cat([gx, gy], dim=-1).reshape(b * n, h, w, 2)
    src = x.float().reshape(b * n, h, w, c).permute(0, 3, 1, 2)
    out = F.grid_sample(src, grid, mode="bilinear", align_corners=True)
    out = out.reshape(b, n, c, h, w).permute(0, 1, 3, 4, 2)
    inside = (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
    valid = (inside & (depth_dst > 1e-4)).float()
    return out, valid


@torch.no_grad()
def hole_stats(mask: torch.Tensor) -> Dict[str, float]:
    """空洞统计（mask=1 有效）：返回 hole_ratio 与边界占比。"""
    hole = (mask < 0.5).float()
    ratio = float(hole.mean())
    # 与有效区域相邻的空洞像素（填充收益最高的地方）
    k = torch.ones(1, 1, 3, 3, device=mask.device)
    nb = F.conv2d(hole.permute(0, 1, 4, 2, 3).reshape(-1, 1, mask.shape[2], mask.shape[3]), k, padding=1)
    boundary = float((nb > 0).float().mean())
    return {"hole_ratio": ratio, "hole_boundary_ratio": boundary}
