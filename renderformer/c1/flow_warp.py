# -*- coding: utf-8 -*-
"""Analytic and learned flow for keyframe reprojection and visibility tests."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FlowNet",
    "flow_from_geometry",
    "warp_with_flow",
    "fwd_bwd_occlusion",
    "save_flow",
    "load_flow",
    "count_params",
]


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class _Conv(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1),
            nn.GroupNorm(4 if cout % 4 == 0 else 1, cout),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FlowNet(nn.Module):
    """Predict a pixel displacement residual over the analytic flow."""

    IN_CHANNELS = 16

    def __init__(self, base: int = 16):
        super().__init__()
        self.base = int(base)
        b = self.base
        self.e1 = _Conv(self.IN_CHANNELS, b)
        self.e2 = _Conv(b, b * 2, stride=2)
        self.e3 = _Conv(b * 2, b * 4, stride=2)
        self.d2 = _Conv(b * 4 + b * 2, b * 2)
        self.d1 = _Conv(b * 2 + b, b)
        self.head = nn.Conv2d(b, 2, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        y = F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, s2], dim=1))
        y = F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d1(torch.cat([y, s1], dim=1))
        depth = x[:, :1]
        # Coarse depth is most ambiguous near discontinuities. Preserve the
        # geometric prior on smooth surfaces, especially during small motions.
        depth_range = F.max_pool2d(depth, 5, stride=1, padding=2)
        depth_range += F.max_pool2d(-depth, 5, stride=1, padding=2)
        edge_weight = (4.0 * (depth_range - 0.015)).clamp(0.0, 1.0)
        return self.head(y) * edge_weight + x[:, -2:] * x.shape[-1]


def flow_features(depth_dst, depth_src, color_dst, color_src, fov_dst, fov_src, flow):
    """Pack destination and reference depth, RGB, normals and a geometric prior."""
    from renderformer.hybrid.sacf_data import normals_from_depth

    def features(depth, color, fov):
        normal = normals_from_depth(depth, fov) * (depth > 0)
        return torch.cat((torch.log1p(depth.clamp_min(0)),
                          torch.log1p(color.clamp_min(0)), normal), dim=-1)

    b, n, h, w, _ = flow.shape
    packed = torch.cat((features(depth_dst, color_dst, fov_dst),
                        features(depth_src, color_src, fov_src), flow / w), dim=-1)
    return packed.reshape(b * n, h, w, -1).permute(0, 3, 1, 2).contiguous()


def coarsen_flow_depth(depth: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return depth
    b, n, h, w, _ = depth.shape
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    flat = depth.reshape(b * n, 1, h, w)
    coarse = F.interpolate(flat, size=size, mode="nearest-exact")
    return F.interpolate(coarse, size=(h, w), mode="nearest-exact").reshape_as(depth)


def save_flow_net(net: FlowNet, path: str | Path, meta: dict) -> None:
    torch.save({"state_dict": net.state_dict(), "base": net.base, "meta": meta}, path)


def load_flow_net(path: str | Path, device=None) -> FlowNet:
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = FlowNet(base=state["base"])
    net.load_state_dict(state["state_dict"])
    return net.to(device).eval()


def flow_from_geometry(
    depth_dst: torch.Tensor,
    c2w_src: torch.Tensor,
    fov_src: torch.Tensor,
    c2w_dst: torch.Tensor,
    fov_dst: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """解析光流：dst 像素 → src 像素的位移（单位：像素）。

    Returns:
        flow:  [B,N,H,W,2]，`warp_with_flow` 直接可用
        valid: [B,N,H,W,1]，1=投影落在 src 画面内且深度有效
    """
    from renderformer.hybrid.sacf_data import motion_from_depth

    motion, valid = motion_from_depth(depth_dst, c2w_src, fov_src, c2w_dst, fov_dst)
    valid = valid * (torch.isfinite(depth_dst) & (depth_dst > 0))
    return torch.where(valid.bool(), motion, 0.0), valid


@torch.no_grad()
def warp_with_flow(
    image: torch.Tensor,
    flow: torch.Tensor,
    *,
    mode: str = "bilinear",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """按光流搬图：out(y,x) = image(y+dy, x+dx)。

    Args:
        image: [B,N,H,W,C]
        flow:  [B,N,H,W,2]（像素单位，与 image 同分辨率）
    Returns:
        warped: [B,N,H,W,C]
        valid:  [B,N,H,W,1] 采样点是否落在图内
    """
    if image.dim() != 5 or flow.shape[:4] != image.shape[:4]:
        raise ValueError(f"形状不匹配: image {tuple(image.shape)} flow {tuple(flow.shape)}")
    b, n, h, w, c = image.shape
    device = image.device
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=flow.dtype),
        torch.arange(w, device=device, dtype=flow.dtype),
        indexing="ij",
    )
    grid_x = xs[None, None] + flow[..., 0]
    grid_y = ys[None, None] + flow[..., 1]
    gx = (grid_x / max(w - 1, 1)) * 2.0 - 1.0
    gy = (grid_y / max(h - 1, 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(b * n, h, w, 2)
    src = image.float().reshape(b * n, h, w, c).permute(0, 3, 1, 2)
    out = F.grid_sample(src, grid.float(), mode=mode, align_corners=True, padding_mode="zeros")
    out = out.reshape(b, n, c, h, w).permute(0, 1, 3, 4, 2)
    eps = 1e-4  # Same-camera round trips can differ by floating-point round-off.
    valid = ((grid_x >= -eps) & (grid_x <= w - 1 + eps)
             & (grid_y >= -eps) & (grid_y <= h - 1 + eps)).float().unsqueeze(-1)
    return out, valid


@torch.no_grad()
def fwd_bwd_occlusion(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    *,
    tau: float = 1.0,
    backward_valid: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """前向-后向一致性校验。

    flow_fwd: 帧 t → t-1（当前实现里即 dst→src 的采样位移）
    flow_bwd: 帧 t-1 → t
    判据：|flow_fwd(x) + flow_bwd(x + flow_fwd(x))| > tau  → 遮挡
    """
    back, within = warp_with_flow(flow_bwd, flow_fwd)
    err = (flow_fwd + back).norm(dim=-1, keepdim=True)
    reject = (err > tau) | ~torch.isfinite(err) | (within == 0)
    if backward_valid is not None:
        support, _ = warp_with_flow(backward_valid, flow_fwd)
        reject |= support < 0.999
    occ = reject.float()
    return occ, occ.flatten(1).mean(dim=1)


def bidirectional_flow(depth_dst, depth_src, color_dst, color_src, c2w_dst, fov_dst,
                       c2w_src, fov_src, *, net=None, depth_scale=1.0):
    """Return destination-to-keyframe and keyframe-to-destination displacement."""
    depth_dst = coarsen_flow_depth(depth_dst, depth_scale)
    depth_src = coarsen_flow_depth(depth_src, depth_scale)
    forward, valid = flow_from_geometry(depth_dst, c2w_src, fov_src, c2w_dst, fov_dst)
    backward, back_valid = flow_from_geometry(depth_src, c2w_dst, fov_dst, c2w_src, fov_src)
    if net is not None:
        inputs = flow_features(depth_dst, depth_src, color_dst, color_src, fov_dst, fov_src, forward)
        reverse = flow_features(depth_src, depth_dst, color_src, color_dst, fov_src, fov_dst, backward)
        prediction = net(torch.cat((inputs, reverse))).permute(0, 2, 3, 1)
        fwd, bwd = prediction.chunk(2)
        forward, backward = fwd.reshape_as(forward), bwd.reshape_as(backward)
        # A learned correspondence can recover a coarse-depth miss.
        valid, back_valid = torch.ones_like(valid), torch.ones_like(back_valid)
    return forward, backward, valid, back_valid


def reprojection_keep(flow, backward, valid, back_valid, depth_dst, depth_src, *, tau):
    """Reject missing surfaces and inconsistent round trips before sampling history."""
    occ, _ = fwd_bwd_occlusion(flow, backward, tau=tau,
                               backward_valid=back_valid * (depth_src > 0))
    return valid * (depth_dst > 0) * (1.0 - occ)


def save_flow(path: str | Path, flow: torch.Tensor, meta: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"flow": flow.detach().cpu(), "meta": meta or {}}, path)


def load_flow(path: str | Path) -> torch.Tensor:
    return torch.load(str(path), map_location="cpu", weights_only=False)["flow"]
