# -*- coding: utf-8 -*-
"""GBuffer 导出：Eevee pass → numpy 数组（depth / normal / albedo / direct / combined）。

Blender 5.x 的合成器没有 `CompositorNodeComposite`，最终图像由
`scene.compositing_node_group` 的 `NodeGroupOutput` 决定。因此这里的做法是：

    每个 pass 单独一次渲染
    RLayers.<pass> → NodeGroupOutput → 写 EXR → 读回 numpy

pass 依次为：Depth / Normal / Diffuse Color / Diffuse Direct / Glossy Direct / Image。
单次渲染开销 ~1 秒（256²、Eevee），离线导出可接受；交互预览时只在刷新帧调用。

注意：
  - Z pass 是**沿视轴的距离**，而 RenderFormer 的重投影用视线距离；
    `z_to_ray_distance()` 负责换算；
  - Normal pass 是**世界空间**法线（未归一化到视图空间），SACF 直接可用；
  - Direct = Diffuse Direct + Glossy Direct（两次渲染相加），与 RF 的 D 语义最接近。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np

__all__ = [
    "PASSES",
    "ensure_compositor",
    "render_pass",
    "export_gbuffer",
    "z_to_ray_distance",
]

PASSES = ("Depth", "Normal", "Diffuse Color", "Diffuse Direct", "Glossy Direct", "Image")

_PASS_FLAGS = {
    "Depth": "use_pass_z",
    "Normal": "use_pass_normal",
    "Diffuse Color": "use_pass_diffuse_color",
    "Diffuse Direct": "use_pass_diffuse_direct",
    "Glossy Direct": "use_pass_glossy_direct",
    "Image": "use_pass_combined",
}


def _view_layer(scene):
    return scene.view_layers[0] if len(scene.view_layers) else scene.view_layers.new("ViewLayer")


def ensure_compositor(scene) -> Any:
    """建立（或复用）合成器节点组，返回 (node_tree, rlayers_node, output_node)。"""
    import bpy

    vl = _view_layer(scene)
    for name, flag in _PASS_FLAGS.items():
        if hasattr(vl, flag):
            setattr(vl, flag, True)

    ng = scene.compositing_node_group
    if ng is None or "BridgeRLayers" not in [n.name for n in ng.nodes]:
        ng = bpy.data.node_groups.new("BridgeCompositor", "CompositorNodeTree")
        # 输出口必须存在，否则 NodeGroupOutput 没有输入
        if not any(s.in_out == "OUTPUT" for s in ng.interface.items_tree):
            ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        rl.name = "BridgeRLayers"
        out = ng.nodes.new("NodeGroupOutput")
        out.name = "BridgeOutput"
        scene.compositing_node_group = ng
    rl = ng.nodes["BridgeRLayers"]
    out = ng.nodes["BridgeOutput"]
    return ng, rl, out


def _connect(ng, rl, out, pass_name: str) -> bool:
    """把某个 pass 接到输出；pass 不存在时返回 False。"""
    if pass_name not in [s.name for s in rl.outputs]:
        return False
    for link in list(ng.links):
        if link.to_node == out:
            ng.links.remove(link)
    ng.links.new(rl.outputs[pass_name], out.inputs[0])
    return True


def _read_exr(path: Path) -> Optional[np.ndarray]:
    """用 Blender 自带的图像 API 读 EXR（避免依赖 OpenEXR/imageio）。"""
    import bpy

    if not path.is_file():
        return None
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape(h, w, 4)[::-1]  # Blender 像素自下而上
        return np.ascontiguousarray(arr)
    finally:
        bpy.data.images.remove(img)


def render_pass(
    scene,
    pass_name: str,
    out_dir: str | Path,
    *,
    resolution: Optional[int] = None,
    suffix: str = "",
) -> Optional[np.ndarray]:
    """渲染单个 pass 并返回 [H,W,4] float32（读不到时返回 None）。"""
    import bpy

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if resolution:
        scene.render.resolution_x = int(resolution)
        scene.render.resolution_y = int(resolution)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False

    ng, rl, out = ensure_compositor(scene)
    if not _connect(ng, rl, out, pass_name):
        return None
    stem = out_dir / f"{pass_name.replace(' ', '_').lower()}{suffix}"
    scene.render.filepath = str(stem)
    bpy.ops.render.render(write_still=True)
    # Blender 5.x 在 write_still 时写成 "<filepath>.exr"（不再补帧号）
    for cand in (stem.with_suffix(".exr"), Path(str(stem) + ".exr"),
                 stem.parent / f"{stem.name}0001.exr"):
        arr = _read_exr(cand)
        if arr is not None:
            return arr
    return None


def z_to_ray_distance(z: np.ndarray, fov_deg: float) -> np.ndarray:
    """Z pass（沿视轴距离）→ 视线距离。

    对每个像素，视线方向在本地的 (x,y) 偏移由 fov 决定：
        cosθ = 1 / sqrt(1 + (u/f)² + (v/f)²),  f = (H/2)/tan(fov/2)
    """
    h, w = z.shape[:2]
    f = (h / 2.0) / math.tan(0.5 * math.radians(float(fov_deg)))
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    u = (xs + 0.5 - w / 2.0) / f
    v = -(ys + 0.5 - h / 2.0) / f
    cos = 1.0 / np.sqrt(1.0 + u * u + v * v)
    return (z / np.maximum(cos, 1e-6)).astype(np.float32)


def export_gbuffer(
    out_dir: str | Path,
    *,
    scene=None,
    resolution: int = 256,
    passes: Sequence[str] = PASSES,
    fov_deg: Optional[float] = None,
    save_npy: bool = True,
) -> Dict[str, Any]:
    """导出整套 GBuffer，返回 {pass_name: npy 路径} 与统计。

    除逐 pass 数组外，额外生成：
        direct.exr/npy  = Diffuse Direct + Glossy Direct
        depth_ray       = Z 换算成视线距离
    """
    import bpy

    if scene is None:
        scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError("场景没有活动相机")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if fov_deg is None:
        fov_deg = math.degrees(scene.camera.data.angle)

    saved: Dict[str, str] = {}
    arrays: Dict[str, np.ndarray] = {}
    for name in passes:
        arr = render_pass(scene, name, out_dir, resolution=resolution)
        if arr is None:
            print(f"[gbuffer] 跳过（pass 不可用）: {name}")
            continue
        arrays[name] = arr
        if save_npy:
            p = out_dir / f"{name.replace(' ', '_').lower()}.npy"
            np.save(p, arr)
            saved[name] = str(p)

    if "Diffuse Direct" in arrays or "Glossy Direct" in arrays:
        direct = np.zeros_like(next(iter(arrays.values())))
        for k in ("Diffuse Direct", "Glossy Direct"):
            if k in arrays:
                direct += arrays[k]
        arrays["Direct"] = direct
        if save_npy:
            p = out_dir / "direct.npy"
            np.save(p, direct)
            saved["Direct"] = str(p)

    if "Depth" in arrays:
        z = arrays["Depth"][..., 0]
        # Blender 的 Z pass 对"没打到任何几何"的像素写一个极大值（通常 1e10），
        # 必须清成 0，否则重投影/上采样会被无穷远点污染。
        z = np.where(z >= 1e6, 0.0, z).astype(np.float32)
        arrays["Depth"][..., 0] = z
        depth_ray = z_to_ray_distance(z, fov_deg)[..., None]
        arrays["DepthRay"] = np.concatenate([depth_ray, arrays["Depth"][..., 1:]], axis=-1)
        if save_npy:
            p = out_dir / "depth_ray.npy"
            np.save(p, arrays["DepthRay"])
            saved["DepthRay"] = str(p)
            np.save(out_dir / "depth.npy", arrays["Depth"])
            saved["Depth"] = str(out_dir / "depth.npy")

    meta = {
        "resolution": int(resolution),
        "fov_deg": float(fov_deg),
        "passes": list(arrays.keys()),
        "files": saved,
    }
    with open(out_dir / "gbuffer.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta
