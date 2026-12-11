# -*- coding: utf-8 -*-
"""I3b：学习光流 + 前向-后向遮挡检测 + 遮挡感知填充。

两级路线（论文 4.5 的落地顺序）：
  I3a（已实现，见 `depth_warp.py`）：真实深度 + 前后向一致性 + push-pull 填洞，无训练；
  I3b（本模块）：用网络估计 dense flow 替代几何投影，处理 I3a 仍然失败的大转角 / 非线性运动。

当前状态（务必如实写进论文）：
  - `FlowNet` 是**结构与训练接口**，仓库里没有训练好的权重；
  - 为此 `flow_from_geometry()` 提供了一个"解析光流"（由两帧深度 + 相机矩阵算出），
    可以直接替代 `analytic_plane_depth` 做消融，不依赖训练；
  - 结论层面：在拿到 I3b 权重之前，4.5 的定量结果应只声称 I3a（真实深度 + 遮挡判据 + 填洞）。

监督来源（写清楚，避免被问倒）：
  1. 用渲染器的 motion vector（由深度 + 相机矩阵解析得到）当伪标签，自监督微调；
  2. 用光度一致性损失（warp 后亮度差）+ 平滑项做无监督训练；
  3. 若将来接入 Blender，可用 Cycles 的 motion pass 做真值。
"""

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
    """轻量 encoder-decoder：输入前后帧深度（+梯度），输出像素级光流。

    输入 6 通道：[depth_src, depth_dst, ∇depth_src(2), ∇depth_dst(2)]（已归一化）
    输出 2 通道：[du, dv]（单位：像素）
    参数量约 0.1 M（base=16），远小于 RAFT-S（~1 M）。
    """

    IN_CHANNELS = 6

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        y = F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d2(torch.cat([y, s2], dim=1))
        y = F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.d1(torch.cat([y, s1], dim=1))
        return self.head(y)


def _depth_feats(depth_src: torch.Tensor, depth_dst: torch.Tensor, scale: float = 20.0) -> torch.Tensor:
    """把两帧深度整理成 6 通道输入（含一阶梯度），形状 [B*N,6,H,W]。"""
    if depth_src.dim() == 5:
        b, n, h, w, _ = depth_src.shape
        ds = depth_src.reshape(b * n, h, w, 1)
        dd = depth_dst.reshape(b * n, h, w, 1)
    else:  # pragma: no cover
        ds, dd = depth_src, depth_dst
    ds = (ds.clamp(0, scale) / scale).permute(0, 3, 1, 2)
    dd = (dd.clamp(0, scale) / scale).permute(0, 3, 1, 2)
    gs = torch.cat([ds[:, :, :, 1:] - ds[:, :, :, :-1], torch.zeros_like(ds[:, :, :, :1])], dim=3)
    gd = torch.cat([dd[:, :, :, 1:] - dd[:, :, :, :-1], torch.zeros_like(dd[:, :, :, :1])], dim=3)
    return torch.cat([ds, dd, gs, gd], dim=1)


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
    return motion, valid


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
    gx = (grid_x / (w - 1)) * 2.0 - 1.0
    gy = (grid_y / (h - 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(b * n, h, w, 2)
    src = image.float().reshape(b * n, h, w, c).permute(0, 3, 1, 2)
    out = F.grid_sample(src, grid, mode=mode, align_corners=True, padding_mode="zeros")
    out = out.reshape(b, n, c, h, w).permute(0, 1, 3, 4, 2)
    valid = ((grid_x >= 0) & (grid_x <= w - 1) & (grid_y >= 0) & (grid_y <= h - 1)).float().unsqueeze(-1)
    return out, valid


@torch.no_grad()
def fwd_bwd_occlusion(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    *,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """前向-后向一致性校验。

    flow_fwd: 帧 t → t-1（当前实现里即 dst→src 的采样位移）
    flow_bwd: 帧 t-1 → t
    判据：|flow_fwd(x) + flow_bwd(x + flow_fwd(x))| > tau  → 遮挡
    """
    b, n, h, w, _ = flow_fwd.shape
    device = flow_fwd.device
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=flow_fwd.dtype),
        torch.arange(w, device=device, dtype=flow_fwd.dtype),
        indexing="ij",
    )
    sx = xs[None, None] + flow_fwd[..., 0]
    sy = ys[None, None] + flow_fwd[..., 1]
    gx = (sx / (w - 1)) * 2.0 - 1.0
    gy = (sy / (h - 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).reshape(b * n, h, w, 2)
    back = F.grid_sample(
        flow_bwd.float().reshape(b * n, h, w, 2).permute(0, 3, 1, 2),
        grid,
        mode="bilinear",
        align_corners=True,
        padding_mode="zeros",
    ).reshape(b, n, 2, h, w).permute(0, 1, 3, 4, 2)
    err = (flow_fwd + back).norm(dim=-1, keepdim=True)
    outside = ((sx < 0) | (sx > w - 1) | (sy < 0) | (sy > h - 1)).float().unsqueeze(-1)
    occ = ((err > tau).float() + outside).clamp(0.0, 1.0)
    return occ, occ.flatten(1).mean(dim=1)


def save_flow(path: str | Path, flow: torch.Tensor, meta: Optional[dict] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"flow": flow.detach().cpu(), "meta": meta or {}}, path)


def load_flow(path: str | Path) -> torch.Tensor:
    return torch.load(str(path), map_location="cpu", weights_only=False)["flow"]
