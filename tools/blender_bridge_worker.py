#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Blender 端桥接 worker（headless）。

必须在 Blender 内运行：
  blender -b --factory-startup --python tools/blender_bridge_worker.py -- \
      --scene_json examples/cbox.json --split_dir tmp/bridge_test/cbox/split \
      --out_npz tmp/bridge_test/cbox/scene_export.npz \
      --gbuffer_dir tmp/bridge_test/cbox/gbuffer --resolution 256

也可以直接对已有工程：
  blender -b my.blend --python tools/blender_bridge_worker.py -- --out_npz ...

两种模式：
  1. `--scene_json`：按 JSON 重建场景（导入 split OBJ + 建材质 + 摆相机），
     用于"没有 .blend 也能验证桥接"，与 `scene_processor/to_h5.py` 同源；
  2. `--blend` / 什么都不给：直接用当前工程（真正的编辑器路径）。

输出：
  - `<out_npz>`（triangles/vn/texture/mask/c2w/fov）+ 同名 json 侧车；
  - 可选 `<gbuffer_dir>`（depth/normal/albedo/direct/image 的 npy）。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "--" in sys.argv:
    ARGV = sys.argv[sys.argv.index("--") + 1:]
else:  # 兼容直接 python 调用（非 Blender）
    ARGV = sys.argv[1:]


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CacheFormer Blender bridge worker")
    p.add_argument("--scene_json", type=str, default=None)
    p.add_argument("--split_dir", type=str, default=None)
    p.add_argument("--blend", type=str, default=None)
    p.add_argument("--out_npz", type=str, required=True)
    p.add_argument("--gbuffer_dir", type=str, default=None)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--texture_size", type=int, default=32)
    p.add_argument("--camera_index", type=int, default=0)
    p.add_argument("--save_blend", type=str, default=None,
                   help="把重建出的场景另存为 .blend（用于验证 '--blend' 路径）")
    return p.parse_args(ARGV)


def _look_at_c2w(position, target, up=(0.0, 0.0, 1.0)):
    """与 `scene_processor/to_h5.py::look_at_to_c2w` 同一约定（z 轴指向相机后方）。"""
    import numpy as np
    from mathutils import Matrix, Vector

    pos = Vector(position)
    tgt = Vector(target)
    upv = Vector(up)
    forward = (tgt - pos).normalized()
    right = forward.cross(upv)
    if right.length < 1e-8:
        right = forward.cross(Vector((0.0, 1.0, 0.0)))
    right.normalize()
    up2 = right.cross(forward).normalized()
    m = Matrix.Identity(4)
    for i in range(3):
        m[i][0] = right[i]
        m[i][1] = up2[i]
        m[i][2] = -forward[i]
        m[i][3] = pos[i]
    return np.array(m, dtype="float32")


def build_scene_from_json(scene_json: Path, split_dir: Path, resolution: int,
                          samples: int, camera_index: int) -> None:
    import bpy

    from blender_bridge import material_map

    cfg = json.loads(scene_json.read_text(encoding="utf-8"))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.film_transparent = False

    world = bpy.data.worlds.new("BridgeWorld") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs[1].default_value = 0.0

    json_materials = {}
    for key, obj_cfg in cfg["objects"].items():
        obj_path = split_dir / f"{key}.obj"
        if not obj_path.is_file():
            print(f"[bridge] 跳过缺失网格：{obj_path}")
            continue
        bpy.ops.wm.obj_import(
            filepath=str(obj_path), forward_axis="Y", up_axis="Z"
        )
        ob = bpy.context.selected_objects[0]
        ob.name = key
        mat_cfg = dict(obj_cfg.get("material", {}))
        params = material_map.params_from_json(mat_cfg)
        mat = material_map.make_principled_material(f"mat_{key}", params)
        ob.data.materials.clear()
        ob.data.materials.append(mat)
        json_materials[key] = mat_cfg
    print(f"[bridge] 导入对象 {len(json_materials)} 个")

    cams = cfg.get("cameras") or []
    if not cams:
        raise RuntimeError("scene JSON 没有相机")
    cam_cfg = cams[min(camera_index, len(cams) - 1)]
    cam_data = bpy.data.cameras.new("BridgeCam")
    cam_data.angle = math.radians(float(cam_cfg["fov"]))
    cam_data.sensor_fit = "AUTO"
    cam = bpy.data.objects.new("BridgeCam", cam_data)
    scene.collection.objects.link(cam)
    c2w = _look_at_c2w(cam_cfg["position"], cam_cfg["look_at"], cam_cfg.get("up", (0, 0, 1)))
    from mathutils import Matrix

    cam.matrix_world = Matrix([list(row) for row in c2w])
    scene.camera = cam
    print(f"[bridge] 相机 fov={cam_cfg['fov']} pos={cam_cfg['position']}")
    return json_materials


def main() -> int:
    args = _parse()
    import bpy

    from blender_bridge import gbuffer_exporter, scene_exporter

    json_materials = None
    if args.scene_json:
        scene_json = Path(args.scene_json).resolve()
        split_dir = Path(args.split_dir).resolve() if args.split_dir else scene_json.parent / "split"
        json_materials = build_scene_from_json(
            scene_json, split_dir, args.resolution, args.samples, args.camera_index
        )
        if args.save_blend:
            out_blend = Path(args.save_blend).resolve()
            out_blend.parent.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
            print(f"[bridge] 另存 .blend → {out_blend}")
    elif args.blend:
        bpy.ops.wm.open_mainfile(filepath=str(Path(args.blend).resolve()))

    scene = bpy.context.scene
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution

    stats = scene_exporter.export_scene(
        args.out_npz,
        scene=scene,
        texture_size=args.texture_size,
        json_materials=json_materials,
        meta={"mode": "scene_json" if args.scene_json else "blend",
              "resolution": args.resolution},
    )
    print(f"[bridge] 导出场景：{stats['total_triangles']} 三角形 → {args.out_npz}")

    gb_meta = None
    if args.gbuffer_dir:
        gb_meta = gbuffer_exporter.export_gbuffer(
            args.gbuffer_dir, scene=scene, resolution=args.resolution
        )
        print(f"[bridge] GBuffer pass: {gb_meta['passes']}")

    result = {"scene": stats, "gbuffer": gb_meta}
    print("[bridge] RESULT " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
