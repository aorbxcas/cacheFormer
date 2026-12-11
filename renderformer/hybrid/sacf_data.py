# -*- coding: utf-8 -*-
"""SACF 的数据构造：GBuffer 代理特征、warp 样本、置信度标签。

没有 Blender 的 GBuffer 时（当前状态），用**深度反推**得到等价特征：
  depth   ← 直接光栅的深度缓冲（raycast 模式）或解析平面深度（仅冒烟）
  normal  ← 由深度反投影求有限差分法线（`normals_from_depth`）
  motion  ← 由两帧深度 + 相机矩阵反投影得到屏幕位移（`motion_from_depth`）
  ∇L      ← 参考亮度梯度
  I_warp  ← 上一帧间接光按当前相机重投影

这样 SACF 的输入在语义上仍是 4.4.2 列的 GBuffer 特征，只是来源是深度而非引擎 pass；
论文里必须写清这一点（`features_source="depth_derived"`）。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from renderformer.utils.ray_generator import RayGenerator

__all__ = [
    "camera_space_rays",
    "normals_from_depth",
    "edge_from_depth_normal",
    "motion_from_depth",
    "pack_features",
    "alpha_target",
    "orbit_cameras",
    "orbit_from_camera",
    "scene_bounds",
    "SACFDataset",
    "save_sample",
]

_ray_gen = RayGenerator()


# --------------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------------- #
def _ensure_fov(fov: torch.Tensor) -> torch.Tensor:
    return fov.unsqueeze(-1) if fov.dim() == 2 else fov


def camera_space_rays(fov_deg: torch.Tensor, resolution: int, device=None,
                      dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回相机坐标下的 (u, v) 归一化方向（x 右、y 上、z 朝前为负）；[B,N,H,W]。

    这里只依赖 fov，不依赖 c2w，方便在纯深度运算里复用。
    """
    fov = _ensure_fov(torch.as_tensor(fov_deg, dtype=dtype, device=device))
    h = w = int(resolution)
    if fov.dim() == 3:
        fov = fov[..., 0]
    f = (h / 2.0) / torch.tan(0.5 * torch.deg2rad(fov))
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    x = (xs + 0.5 - w / 2.0) / f[..., None, None]
    y = -(ys + 0.5 - h / 2.0) / f[..., None, None]
    return x, y


def normals_from_depth(depth: torch.Tensor, fov: torch.Tensor) -> torch.Tensor:
    """由深度反投影求世界法线。

    Args:
        depth: [B,N,H,W,1] 视线距离（与 reproject 的 depth 一致）
        fov:   [B,N,1] 或 [B,N]
    Returns:
        normal: [B,N,H,W,3]，单位向量；无效像素填 0。
    """
    if depth.dim() != 5:
        raise ValueError(f"depth 需为 [B,N,H,W,1]，得到 {tuple(depth.shape)}")
    b, n, h, w, _ = depth.shape
    d = depth.float().clamp_min(1e-4)
    x, y = camera_space_rays(fov, h, depth.device, d.dtype)  # [B,N,h,w]
    # 相机坐标点（z 朝前为 -1 方向，故 pz = -d）
    px, py, pz = x * d[..., 0], y * d[..., 0], -d[..., 0]
    pts = torch.stack([px, py, pz], dim=-1)  # [B,N,H,W,3]

    dx = torch.zeros_like(pts)
    dy = torch.zeros_like(pts)
    dx[..., :, :-1, :] = pts[..., :, 1:, :] - pts[..., :, :-1, :]
    dx[..., :, -1, :] = dx[..., :, -2, :]
    dy[..., :-1, :, :] = pts[..., 1:, :, :] - pts[..., :-1, :, :]
    dy[..., -1, :, :] = dy[..., -2, :, :]
    nrm = torch.cross(dx, dy, dim=-1)
    nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # 统一朝向相机（相机在原点，视线方向约为 -z）
    sign = torch.sign((nrm * pts).sum(dim=-1, keepdim=True))
    nrm = nrm * torch.where(sign == 0, torch.ones_like(sign), -sign)
    return nrm


def _grad_2d(x: torch.Tensor) -> torch.Tensor:
    """[B,N,H,W] 的前向差分梯度（边界置 0），返回 [B,N,H,W,2]。"""
    gx = torch.zeros_like(x)
    gy = torch.zeros_like(x)
    gx[..., :, :-1] = x[..., :, 1:] - x[..., :, :-1]
    gy[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
    return torch.stack([gx, gy], dim=-1)


def edge_from_depth_normal(depth: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """边缘强度 ∈ [0,1]：深度梯度 + 法线梯度，供 SACF 的边缘保持损失使用。"""
    d = depth.float()[..., 0]  # [B,N,H,W]
    dn = (d / d.mean().clamp_min(1e-6)).clamp(0, 8)
    e_depth = _grad_2d(dn).abs().sum(dim=-1, keepdim=True)
    n = normal.float()
    e_norm = (
        _grad_2d(n[..., 0]).abs().sum(-1, keepdim=True)
        + _grad_2d(n[..., 1]).abs().sum(-1, keepdim=True)
        + _grad_2d(n[..., 2]).abs().sum(-1, keepdim=True)
    )
    edge = 0.5 * e_depth + 0.5 * e_norm
    edge = edge / edge.amax().clamp_min(1e-6)
    return edge.clamp(0.0, 1.0)


def motion_from_depth(
    depth_dst: torch.Tensor,
    c2w_src: torch.Tensor,
    fov_src: torch.Tensor,
    c2w_dst: torch.Tensor,
    fov_dst: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """屏幕空间运动矢量（单位：像素），src→dst 的对应关系。

    对每个 dst 像素：用 dst 深度反投影到世界，再投到 src 相机，得到 (u_src, v_src)；
    motion = (u_src − u_dst, v_src − v_dst)。返回 (motion [B,N,H,W,2], valid [B,N,H,W,1])。
    """
    if depth_dst.dim() != 5:
        raise ValueError("depth_dst 需为 [B,N,H,W,1]")
    b, n, h, w, _ = depth_dst.shape
    device = depth_dst.device
    c2w_dst = c2w_dst.float().to(device)
    c2w_src = c2w_src.float().to(device)
    # dst 世界点
    rays_o, rays_d = _ray_gen(c2w_dst, torch.deg2rad(_ensure_fov(fov_dst.float())), h)
    pts = rays_o[:, :, None, None, :] + rays_d * depth_dst.float()
    # 投到 src
    w2c = torch.linalg.inv(c2w_src)
    R, t = w2c[..., :3, :3], w2c[..., :3, 3]
    pc = torch.einsum("bnij,bnhwj->bnhwi", R, pts) + t[:, :, None, None, :]
    z = (-pc[..., 2:3]).clamp_min(1e-4)
    fov_s = _ensure_fov(fov_src.float())
    fy = fov_s[..., 0] if fov_s.dim() == 3 else fov_s
    f = (h / 2.0) / torch.tan(0.5 * torch.deg2rad(fy))
    f = f[:, :, None, None, None]
    u = pc[..., 0:1] / z * f + (w / 2.0)
    v = -pc[..., 1:2] / z * f + (h / 2.0)
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    u0 = xs[None, None, :, :, None] + 0.5
    v0 = ys[None, None, :, :, None] + 0.5
    motion = torch.cat([u - u0, v - v0], dim=-1)
    front = (pc[..., 2:3] < 0)
    inside = (u > 0) & (u < w) & (v > 0) & (v < h)
    valid = (front & inside).float()
    return motion, valid


# --------------------------------------------------------------------------- #
# 特征打包
# --------------------------------------------------------------------------- #
def _grad(mag: torch.Tensor) -> torch.Tensor:
    """[B,N,H,W,1] → 梯度（gx, gy）[B,N,H,W,2]。"""
    lum = mag[..., 0]
    return _grad_2d(lum)


def pack_features(
    depth: torch.Tensor,
    normal: torch.Tensor,
    motion: torch.Tensor,
    i_warp: torch.Tensor,
    *,
    depth_scale: float = 20.0,
) -> torch.Tensor:
    """把 GBuffer 代理特征拼成 SACF 的 11 通道输入（BHWC）。

    归一化（论文里要写）：
        depth   → clamp(d,0,depth_scale)/depth_scale
        normal  → 单位向量（原值）
        motion  → 像素位移 / W（≈[-1,1]）
        ∇L      → 亮度梯度（log1p 压缩，避免 HDR 主导）
        I_warp  → log1p(clamp(I,0))（HDR 正值压缩）
    """
    if i_warp.shape[-1] != 3:
        raise ValueError("i_warp 需为 3 通道")
    h = i_warp.shape[2]
    d = depth.float().clamp(0, depth_scale) / depth_scale
    m = motion.float() / float(h)
    lum = i_warp.float().mean(-1, keepdim=True)
    g = _grad(lum)
    g = torch.sign(g) * torch.log1p(g.abs())
    iw = torch.log1p(i_warp.float().clamp_min(0.0))
    feats = torch.cat(
        [d.float(), normal.float(), m.float(), g.float(), iw.float()], dim=-1
    )
    assert feats.shape[-1] == 11, feats.shape
    return feats


def reprojection_confidence(depth, normal, motion):
    """Heuristic baseline for skip frames using geometry and pixel motion alone."""
    depth_edge = _grad(torch.log1p(depth.clamp_min(0))).norm(dim=-1, keepdim=True)
    normal_edge = torch.stack([_grad(channel) for channel in normal.split(1, dim=-1)])
    normal_edge = normal_edge.square().sum(dim=(0, -1)).sqrt().unsqueeze(-1)
    displacement = motion.norm(dim=-1, keepdim=True) / depth.shape[-2]
    return torch.exp(-4.0 * depth_edge - normal_edge - 3.0 * displacement)


def alpha_target(
    i_warp: torch.Tensor,
    i_true: torch.Tensor,
    *,
    tau: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """置信度标签：α* = clip(1 − err/(τ·mean_err), 0, 1)。返回 [B,N,H,W,1]。"""
    err = (i_warp - i_true).abs().mean(dim=-1, keepdim=True)
    scale = err.mean().clamp_min(eps)
    return (1.0 - err / (tau * scale)).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# 相机路径
# --------------------------------------------------------------------------- #
def scene_bounds(triangles: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """三角形顶点包围球的中心与半径（用于构造 orbit 相机）。"""
    v = triangles[..., :3, :].reshape(-1, 3).float()
    v = v[torch.isfinite(v).all(dim=-1)]
    if v.numel() == 0:
        return torch.zeros(3), 1.0
    lo, hi = v.min(dim=0).values, v.max(dim=0).values
    center = (lo + hi) / 2.0
    radius = float((hi - lo).norm() / 2.0)
    return center, max(radius, 1e-3)


def orbit_cameras(
    center: torch.Tensor,
    radius: float,
    num_frames: int,
    *,
    fov_deg: float = 37.5,
    start_deg: float = -20.0,
    end_deg: float = 20.0,
    elevation_deg: float = 15.0,
    distance_scale: float = 2.6,
    device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """绕 Y 轴（世界 z-up 时等价于水平轨道）的相机序列。

    Returns:
        c2w: [1,T,4,4]；fov: [1,T,1]（度）
    与 `renderformer.utils.ray_generator` 的约定一致：本地 −z 朝前、+y 向上。
    """
    center = torch.as_tensor(center, dtype=torch.float32, device=device)
    dist = radius * distance_scale
    elev = math.radians(elevation_deg)
    c2ws, fovs = [], []
    for i in range(num_frames):
        t = i / max(1, num_frames - 1)
        ang = math.radians(start_deg + (end_deg - start_deg) * t)
        pos = center + torch.tensor(
            [dist * math.cos(elev) * math.sin(ang),
             -dist * math.cos(elev) * math.cos(ang),
             dist * math.sin(elev)],
            dtype=torch.float32,
            device=device,
        )
        forward = (center - pos)
        forward = forward / forward.norm().clamp_min(1e-8)
        up = torch.tensor([0.0, 0.0, 1.0], device=device)
        right = torch.cross(forward, up, dim=0)
        right = right / right.norm().clamp_min(1e-8)
        up2 = torch.cross(right, forward, dim=0)
        # 相机坐标系：x=right, y=up, z=-forward
        rot = torch.stack([right, up2, -forward], dim=1)
        m = torch.eye(4, device=device)
        m[:3, :3] = rot
        m[:3, 3] = pos
        c2ws.append(m)
        fovs.append(torch.tensor([fov_deg], device=device))
    return torch.stack(c2ws).unsqueeze(0), torch.stack(fovs).unsqueeze(0)


def orbit_from_camera(
    c2w_base: torch.Tensor,
    fov_base: torch.Tensor,
    center: torch.Tensor,
    angles_deg: Sequence[float],
    *,
    device=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """以**场景原相机**为基准，绕世界 z 轴旋转视角（保持原距离与观察目标）。

    为什么不直接用 `orbit_cameras`：现有 H5 场景的相机位置/尺度各不相同（例如 cbox 的
    相机在盒外朝内），用"包围球半径 × 固定倍数"重新摆相机常常把相机放到背面或过远处，
    导致直接光渲染出空图。沿用原相机距离最稳妥，也与历史 benchmark 的变体方式一致。

    Returns:
        c2w: [1,T,4,4]；fov: [1,T,1]（度）
    """
    c2w = torch.as_tensor(c2w_base, dtype=torch.float32, device=device)
    if c2w.dim() == 2:
        c2w = c2w.unsqueeze(0)
    c2w = c2w[0, 0] if c2w.dim() == 4 else c2w[0]
    fov = torch.as_tensor(fov_base, dtype=torch.float32, device=device).reshape(-1)
    fov_deg = float(fov[0]) if fov.numel() else 37.5
    center = torch.as_tensor(center, dtype=torch.float32, device=device).reshape(3)

    # 刚体转台：c2w(θ) = T(center) · Rz(θ) · T(−center) · c2w_base
    # 这样 θ=0 与原相机逐位一致（不会因为"重新对准中心"而改变取景），
    # 也保证相机始终绕竖直轴、以原距离环绕场景。
    shift = torch.eye(4, device=device)
    shift[:3, 3] = -center
    unshift = torch.eye(4, device=device)
    unshift[:3, 3] = center
    c2ws, fovs = [], []
    for deg in angles_deg:
        a = math.radians(float(deg))
        ca, sa = math.cos(a), math.sin(a)
        rot = torch.eye(4, device=device)
        rot[0, 0], rot[0, 1] = ca, -sa
        rot[1, 0], rot[1, 1] = sa, ca
        m = unshift @ rot @ shift @ c2w
        c2ws.append(m)
        fovs.append(torch.tensor([fov_deg], device=device))
    return torch.stack(c2ws).unsqueeze(0), torch.stack(fovs).unsqueeze(0)


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
def save_sample(path: str | Path, **tensors: torch.Tensor) -> None:
    """把样本存成 npz（fp16 压缩，体积约为 fp32 的一半）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, v in tensors.items():
        if v is None:
            continue
        arr = v.detach().cpu().float().numpy()
        arrays[k] = arr.astype(np.float16) if k not in ("name",) else arr
    np.savez_compressed(path, **arrays)


@dataclass
class SACFItem:
    features: torch.Tensor  # [11,H,W]
    direct: torch.Tensor    # [3,H,W]
    i_warp: torch.Tensor    # [3,H,W]
    i_true: torch.Tensor    # [3,H,W]
    ref: torch.Tensor       # [3,H,W]
    edge: torch.Tensor      # [1,H,W]
    alpha_lbl: torch.Tensor # [1,H,W]


class SACFDataset(torch.utils.data.Dataset):
    """读取 sacf_build_dataset.py 产出的 npz 分片。"""

    KEYS = ("features", "direct", "i_warp", "i_true", "ref", "edge", "alpha_lbl")

    def __init__(self, roots: List[str | Path] | str | Path):
        if isinstance(roots, (str, Path)):
            roots = [roots]
        self.files: List[Path] = []
        for r in roots:
            p = Path(r)
            if p.is_file():
                self.files.append(p)
            else:
                self.files.extend(sorted(p.glob("**/*.npz")))
        if not self.files:
            raise FileNotFoundError(f"没有找到 npz 样本: {roots}")
        self.manifest = self._load_manifest(roots)

    @staticmethod
    def _load_manifest(roots) -> Dict:
        for r in roots:
            p = Path(r)
            cand = (p / "manifest.json") if p.is_dir() else p.parent / "manifest.json"
            if cand.is_file():
                with open(cand, "r", encoding="utf-8") as f:
                    return json.load(f)
        return {}

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> SACFItem:
        with np.load(self.files[idx]) as z:
            t = {}
            for k in self.KEYS:
                if k not in z:
                    continue
                arr = torch.from_numpy(z[k].astype(np.float32))
                if arr.dim() == 3:  # npz 约定 BHWC → 训练用 CHW
                    arr = arr.permute(2, 0, 1).contiguous()
                    if arr.shape[0] not in (1, 3, 11):
                        raise ValueError(
                            f"{self.files[idx]} 的 {k} 通道数为 {arr.shape[0]}，"
                            "npz 约定为 BHWC（最后一维是通道）"
                        )
                t[k] = arr
        return SACFItem(**t)  # type: ignore[arg-type]
