# -*- coding: utf-8 -*-
"""场景导出：Blender 场景 → triangles / vn / texture / mask + 相机。

在 Blender 内运行（bpy 可用），输出 `.npz`（Blender 自带 Python 没有 h5py），
再由 `tools/build_bridge_h5.py` 在项目 venv 里转成 H5。

坐标与张量约定（与 `scene_processor/to_h5.py` 对齐）：
    triangles: [T, 3, 3] float32   世界坐标三角形顶点
    vn:        [T, 3, 3] float32   每个角点的法线（与 to_h5 的 vertex_normals[faces] 对应）
    texture:   [T, 13, 32, 32] float16
    mask:      [T] bool
    c2w:       [1, 4, 4] float32
    fov:       [1] float32（角度制）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import material_map

__all__ = [
    "iter_mesh_objects",
    "camera_to_c2w_fov",
    "gather_scene",
    "export_scene",
]

TEXTURE_SIZE = 32


def iter_mesh_objects(scene) -> List[Any]:
    """按对象名排序返回可见网格对象（保证不同运行顺序一致）。"""
    objs = [o for o in scene.objects if o.type == "MESH" and not o.hide_render]
    return sorted(objs, key=lambda o: o.name)


def camera_to_c2w_fov(camera) -> Tuple[np.ndarray, float]:
    """Blender 相机 → (c2w, fov_deg)。

    Blender 相机本地 −Z 朝前、+Y 向上，与仓库约定一致，故 matrix_world 可直接当 c2w。
    `camera.data.angle` 是传感器长边对应的 FOV（角度制），方形分辨率下等价。
    """
    import math

    c2w = np.array(camera.matrix_world, dtype=np.float32)
    fov = float(math.degrees(camera.data.angle))
    return c2w, fov


def _read_corner_colors(mesh) -> Optional[np.ndarray]:
    """读取逐角点颜色（线性 float），返回 [n_loops, 3]；没有颜色属性时返回 None。"""
    try:
        attr = mesh.color_attributes.active_color
    except AttributeError:
        return None
    if attr is None:
        return None
    n_loops = len(mesh.loops)
    n_verts = len(mesh.vertices)
    if attr.domain == "CORNER":
        buf = np.empty(n_loops * 4, dtype=np.float32)
        attr.data.foreach_get("color", buf)
        return buf.reshape(-1, 4)[:, :3]
    if attr.domain == "POINT":
        buf = np.empty(n_verts * 4, dtype=np.float32)
        attr.data.foreach_get("color", buf)
        per_vert = buf.reshape(-1, 4)[:, :3]
        loop_vert = np.empty(n_loops, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_vert)
        return per_vert[loop_vert]
    return None


def _loop_normals(mesh) -> np.ndarray:
    """逐角点法线；5.x 用 corner_normals，旧版本回退到 vertex_normals。"""
    n_loops = len(mesh.loops)
    buf = np.empty(n_loops * 3, dtype=np.float32)
    if hasattr(mesh, "corner_normals"):
        mesh.corner_normals.foreach_get("vector", buf)
        return buf.reshape(-1, 3)
    mesh.calc_normals_split()  # 4.0 及更早
    mesh.loops.foreach_get("normal", buf)
    return buf.reshape(-1, 3)


def gather_scene(
    scene=None,
    *,
    texture_size: int = TEXTURE_SIZE,
    apply_modifiers: bool = True,
    json_materials: Optional[Dict[str, Dict[str, Any]]] = None,
    max_tris: int = 0,
) -> Dict[str, Any]:
    """遍历场景，返回可直接写 npz 的数组字典。

    Args:
        json_materials: 可选，object_name -> material dict（来自 scene JSON）。
                        给了就用 JSON 的材质参数，否则从 .blend 的 Principled 读。
        max_tris: >0 时截断（调试用）。
    """
    import bpy

    if scene is None:
        scene = bpy.context.scene
    if scene.camera is None:
        raise RuntimeError("场景没有活动相机（scene.camera 为空）")

    depsgraph = bpy.context.evaluated_depsgraph_get() if apply_modifiers else None
    json_materials = json_materials or {}

    all_tri: List[np.ndarray] = []
    all_vn: List[np.ndarray] = []
    all_patch: List[np.ndarray] = []
    cache: Dict[Tuple, np.ndarray] = {}
    stats: Dict[str, Any] = {"objects": [], "skipped": []}

    for obj in iter_mesh_objects(scene):
        ev = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
        me = ev.to_mesh() if hasattr(ev, "to_mesh") else None
        if me is None:  # pragma: no cover
            stats["skipped"].append({"object": obj.name, "reason": "no_mesh"})
            continue
        try:
            me.calc_loop_triangles()
            n_tri = len(me.loop_triangles)
            if n_tri == 0:
                stats["skipped"].append({"object": obj.name, "reason": "no_triangles"})
                continue

            mw = np.array(obj.matrix_world, dtype=np.float32)
            rot = mw[:3, :3]
            # 法线用逆转置（非均匀缩放时正确）
            nmat = np.linalg.inv(rot).T

            n_vert = len(me.vertices)
            co = np.empty(n_vert * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            world_v = co @ rot.T + mw[:3, 3]

            tri_idx = np.empty(n_tri * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("vertices", tri_idx)
            tri_idx = tri_idx.reshape(-1, 3)

            loop_idx = np.empty(n_tri * 3, dtype=np.int32)
            me.loop_triangles.foreach_get("loops", loop_idx)
            loop_idx = loop_idx.reshape(-1, 3)

            mat_idx = np.empty(n_tri, dtype=np.int32)
            me.loop_triangles.foreach_get("material_index", mat_idx)

            normals = _loop_normals(me) @ nmat.T
            normals /= np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-12

            colors = _read_corner_colors(me)
            tri_colors = None
            if colors is not None:
                # Blender 颜色属性是线性光；RF 训练数据是 sRGB 编码值
                tri_colors = material_map.linear_to_srgb(colors[loop_idx].mean(axis=1))

            # 材质参数（每个 slot 一份）
            obj_materials = []
            json_cfg = json_materials.get(obj.name)
            for slot in obj.material_slots:
                p = material_map.params_from_principled(slot.material)
                if json_cfg is not None:
                    jp = material_map.params_from_json(json_cfg)
                    # JSON 是这些场景的"真值来源"，specular/roughness/emissive/diffuse 都取它
                    p.update({k: jp[k] for k in ("specular", "roughness", "emissive",
                                                 "emission_strength")})
                    p["diffuse"] = jp["diffuse"]
                obj_materials.append(p)
            if not obj_materials:
                obj_materials = [material_map.params_from_principled(None)]

            # 只有"逐三角随机色"的场景才需要用颜色属性覆盖 diffuse
            use_vertex_colors = bool(
                json_cfg is not None and json_cfg.get("rand_tri_diffuse_seed") is not None
            ) or json_cfg is None
            if not use_vertex_colors:
                tri_colors_used = None
            else:
                tri_colors_used = tri_colors

            patches = np.empty((n_tri, 13, texture_size, texture_size), dtype=np.float32)
            for i in range(n_tri):
                p = obj_materials[min(int(mat_idx[i]), len(obj_materials) - 1)]
                col = (None if tri_colors_used is None
                       else tuple(float(x) for x in tri_colors_used[i]))
                key = (
                    tuple(np.round(p["diffuse"], 5)),
                    tuple(np.round(p["specular"], 5)),
                    round(float(p["roughness"]), 5),
                    tuple(np.round(p["emissive"], 5)),
                    None if col is None else tuple(np.round(col, 3)),
                )
                patch = cache.get(key)
                if patch is None:
                    patch = material_map.texture_patch(p, texture_size, diffuse_override=col)
                    cache[key] = patch
                patches[i] = patch

            all_tri.append(world_v[tri_idx].astype(np.float32))
            all_vn.append(normals[loop_idx].astype(np.float32))
            all_patch.append(patches)
            stats["objects"].append(
                {"object": obj.name, "triangles": int(n_tri),
                 "materials": len(obj_materials),
                 "vertex_colors": bool(tri_colors is not None)}
            )
        finally:
            if hasattr(ev, "to_mesh_clear"):
                ev.to_mesh_clear()

    if not all_tri:
        raise RuntimeError("场景里没有可用网格（检查 hide_render / 是否有三角面）")

    triangles = np.concatenate(all_tri, axis=0)
    vn = np.concatenate(all_vn, axis=0)
    texture = np.concatenate(all_patch, axis=0).astype(np.float16)
    if max_tris and triangles.shape[0] > max_tris:
        triangles, vn, texture = triangles[:max_tris], vn[:max_tris], texture[:max_tris]

    c2w, fov = camera_to_c2w_fov(scene.camera)
    stats.update(
        {
            "camera": scene.camera.name,
            "fov_deg": fov,
            "total_triangles": int(triangles.shape[0]),
            "texture_shape": list(texture.shape),
            "texture_cache_entries": len(cache),
        }
    )
    return {
        "triangles": triangles,
        "vn": vn,
        "texture": texture,
        "mask": np.ones(triangles.shape[0], dtype=bool),
        "c2w": c2w.reshape(1, 4, 4).astype(np.float32),
        "fov": np.asarray([fov], dtype=np.float32),
        "stats": stats,
    }


def export_scene(
    out_npz: str | Path,
    *,
    scene=None,
    texture_size: int = TEXTURE_SIZE,
    json_materials: Optional[Dict[str, Dict[str, Any]]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """导出到 npz（+ 同名 .json 侧车），返回 stats。"""
    data = gather_scene(scene=scene, texture_size=texture_size,
                        json_materials=json_materials)
    out_npz = Path(out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        triangles=data["triangles"],
        vn=data["vn"],
        texture=data["texture"],
        mask=data["mask"],
        c2w=data["c2w"],
        fov=data["fov"],
    )
    sidecar = dict(data["stats"])
    sidecar.update(meta or {})
    sidecar["npz"] = str(out_npz)
    with open(out_npz.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
    return sidecar
