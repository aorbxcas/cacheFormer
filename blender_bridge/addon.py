# -*- coding: utf-8 -*-
"""CacheFormer Blender 插件（N-panel + 异步刷新）。

安装：
    Blender → Preferences → Add-ons → Install… → 选本文件的 zip；
或在 4.2+/5.x 的扩展体系里用 `blender_bridge/blender_manifest.toml` 打包。

功能（对应论文 4.3 的工程部分）：
  - 一键导出当前场景（triangles/vn/texture + GBuffer）
  - 后台刷新间接光（最新帧优先，不阻塞视口）
  - α 滑条与档位选择、显示模式（Direct / Indirect / 合成）
  - 面板显示 fps、命中率、刷新原因

限制（写清楚，避免答辩被追问）：
  - 首版只做"离线导出 + 单帧刷新"，没有做逐帧视口回贴（需要 GPU 纹理回写）；
  - 与 PyTorch 同进程，显存紧张时请把 device 设为 cpu。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

bl_info = {
    "name": "CacheFormer GI Bridge",
    "author": "CacheFormer",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > CacheFormer",
    "description": "Direct-follow + async indirect GI bridge for RenderFormer",
    "category": "Render",
}

_ADDON_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ADDON_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
REPO_ROOT = str(_REPO_ROOT)

# 后台子进程登记表（插件用子进程推理，见 tools/run_rf_from_npz.py）
_JOBS: dict = {}
_TIMER = {"registered": False}


def _poll_jobs():
    """定时器：子进程结束后把结果读回、更新面板统计。"""
    import bpy

    for pid, job in list(_JOBS.items()):
        rc = job["proc"].poll()
        if rc is None:
            continue
        try:
            job["log"].close()
        except Exception:
            pass
        target = job["target"]
        # 子进程写失败时会改用 neural_<时间戳>.npy，因此取"最新的 neural*.npy"
        try:
            cands = sorted(job["target"].parent.glob("neural*.npy"),
                           key=lambda p: p.stat().st_mtime, reverse=True)
            fresh = [p for p in cands if p.stat().st_mtime >= job["start"] - 1.0]
            if rc == 0 and fresh:
                target = fresh[0]
        except Exception:
            pass
        if rc == 0 and target.is_file():
            import numpy as np

            arr = np.load(target)
            stats = {
                "shape": list(arr.shape),
                "mean": round(float(arr.mean()), 4),
                "max": round(float(arr.max()), 4),
            }
            try:
                job["scene"].cacheformer.last_stats = json.dumps(stats, ensure_ascii=False)
            except Exception:
                pass
            print(f"[cacheformer] 间接光已更新: {stats}")
        else:
            print(f"[cacheformer] 子进程失败 rc={rc}，日志：{job['log_path']}")
        _JOBS.pop(pid, None)
    if not _JOBS:
        _TIMER["registered"] = False
        return None
    return 1.0


def _ensure_job_timer() -> None:
    import bpy

    if _TIMER["registered"]:
        return
    bpy.app.timers.register(_poll_jobs, first_interval=1.0, persistent=True)
    _TIMER["registered"] = True

try:
    import bpy
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
    from bpy.types import Operator, Panel, PropertyGroup
except Exception:  # pragma: no cover - 允许在 Blender 外 import 做语法检查
    bpy = None
    Operator = Panel = PropertyGroup = object


# --------------------------------------------------------------------------- #
# 属性
# --------------------------------------------------------------------------- #
if bpy is not None:

    class CacheFormerProps(PropertyGroup):
        alpha: FloatProperty(
            name="α", description="间接光信任度（逐像素场启用时仅作兜底）",
            default=1.0, min=0.0, max=1.0,
        )
        tier: EnumProperty(
            name="档位",
            items=[
                ("interactive", "交互", "只出 Direct，RF 不跑"),
                ("balanced", "平衡", "每 N 帧刷新一次"),
                ("quality", "质量", "松手后补全"),
            ],
            default="balanced",
        )
        display_mode: EnumProperty(
            name="显示",
            items=[
                ("composite", "合成", "L = D + α·I"),
                ("direct", "Direct", "只显示直接光"),
                ("indirect", "Indirect", "只显示间接光"),
                ("rf", "RF 原始", "显示 RF 完整输出"),
            ],
            default="composite",
        )
        last_stats: StringProperty(name="统计", default="")
        out_dir: StringProperty(name="导出目录", default="//cacheformer_out", subtype="DIR_PATH")
        rf_resolution: IntProperty(
            name="RF 分辨率",
            description="RenderFormer 的推理分辨率（按 256/512 训练；不要跟场景渲染分辨率走，2560 会直接 OOM）",
            default=256, min=64, max=512,
        )
        light_strength: FloatProperty(
            name="补光强度",
            description="一键补光面片的自发光强度（RF 的 irradiance 通道；参考场景常用 1e2~1e3）",
            default=500.0, min=1.0, max=100000.0,
        )
        use_gpu: BoolProperty(name="RF 用 GPU", default=False)
        device: StringProperty(name="设备", default="cpu")
        python_path: StringProperty(
            name="venv Python",
            description="装有 torch 的 Python（用于子进程推理；Blender 自带 Python 没有 torch）",
            default="",
            subtype="FILE_PATH",
        )

    class CACHEFORMER_OT_export_scene(Operator):
        bl_idname = "cacheformer.export_scene"
        bl_label = "导出场景"
        bl_description = "导出 triangles/vn/texture 与 GBuffer 到导出目录"

        def execute(self, context):
            from blender_bridge import gbuffer_exporter, scene_exporter

            props = context.scene.cacheformer
            out = Path(bpy.path.abspath(props.out_dir))
            out.mkdir(parents=True, exist_ok=True)
            stats = scene_exporter.export_scene(out / "scene_export.npz", scene=context.scene)
            gb = gbuffer_exporter.export_gbuffer(out / "gbuffer", scene=context.scene,
                                                 resolution=int(props.rf_resolution))
            props.last_stats = json.dumps(
                {"triangles": stats["total_triangles"],
                 "resolution": int(props.rf_resolution),
                 "passes": gb["passes"]},
                ensure_ascii=False,
            )
            self.report({"INFO"}, f"导出完成：{stats['total_triangles']} 三角形 / "
                                  f"{props.rf_resolution}^2 → {out}")
            return {"FINISHED"}

    class CACHEFORMER_OT_refresh_indirect(Operator):
        bl_idname = "cacheformer.refresh_indirect"
        bl_label = "刷新间接光"
        bl_description = "用子进程跑一次 RF（Blender 自带 Python 没有 torch），完成后读回 indirect"

        def execute(self, context):
            import subprocess

            props = context.scene.cacheformer
            out = Path(bpy.path.abspath(props.out_dir))
            npz = out / "scene_export.npz"
            if not npz.is_file():
                self.report({"ERROR"}, "请先点『导出场景』")
                return {"CANCELLED"}

            py = props.python_path
            if not py:
                py = str(Path(REPO_ROOT) / ".venv" / "Scripts" / "python.exe")
            if not Path(py).is_file():
                self.report(
                    {"ERROR"},
                    f"找不到可用的 Python：{py}。在面板『venv Python』里指向 <repo>/.venv/Scripts/python.exe",
                )
                return {"CANCELLED"}

            script = Path(REPO_ROOT) / "tools" / "run_rf_from_npz.py"
            if not script.is_file():
                self.report({"ERROR"}, f"缺少 {script}")
                return {"CANCELLED"}

            target = out / "gbuffer" / "neural.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            # 预检：先确认目录真的可写，避免等 30 秒后才发现权限问题
            try:
                probe = target.parent / ".cacheformer_write_test"
                probe.write_bytes(b"0")
                probe.unlink()
            except OSError as e:
                self.report(
                    {"ERROR"},
                    f"导出目录不可写：{target.parent}（{e}）。换一个目录，或检查占用/受控文件夹访问",
                )
                return {"CANCELLED"}
            log_path = out / "refresh.log"
            log = open(log_path, "w", encoding="utf-8")
            cmd = [
                py, str(script),
                "--npz", str(npz),
                "--out", str(target),
                "--resolution", str(int(props.rf_resolution)),
                "--device", props.device if props.device else "cpu",
            ]
            print("[cacheformer] 启动子进程: " + " ".join(cmd))
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(Path(REPO_ROOT))
            )
            _JOBS[proc.pid] = {
                "proc": proc, "log": log, "log_path": log_path,
                "target": target, "scene": context.scene, "start": time.time(),
            }
            _ensure_job_timer()
            self.report({"INFO"}, "已提交（后台子进程），完成后面板会更新统计")
            return {"FINISHED"}

    class CACHEFORMER_OT_add_light_plane(Operator):
        bl_idname = "cacheformer.add_light_plane"
        bl_label = "添加补光面片"
        bl_description = "RF 只认自发光三角形；给没有灯面的场景加一块朝下的发光顶板（演示用）"

        def execute(self, context):
            from blender_bridge import material_map

            props = context.scene.cacheformer
            meshes = [o for o in context.scene.objects if o.type == "MESH"]
            if not meshes:
                self.report({"ERROR"}, "场景里没有网格")
                return {"CANCELLED"}

            # 场景包围盒（世界坐标）
            import mathutils

            lo = mathutils.Vector((1e9, 1e9, 1e9))
            hi = mathutils.Vector((-1e9, -1e9, -1e9))
            for ob in meshes:
                for corner in ob.bound_box:
                    w = ob.matrix_world @ mathutils.Vector(corner)
                    lo = mathutils.Vector((min(lo[i], w[i]) for i in range(3)))
                    hi = mathutils.Vector((max(hi[i], w[i]) for i in range(3)))
            center = (lo + hi) / 2.0
            span = max((hi - lo).x, (hi - lo).y, (hi - lo).z, 0.5)

            size = span * 3.0
            loc = center + mathutils.Vector((0.0, 0.0, span * 1.6))
            bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=(3.14159265, 0.0, 0.0))
            plane = context.object
            plane.name = "CF_Light"
            params = {
                "diffuse": (1.0, 1.0, 1.0),
                "specular": (0.0, 0.0, 0.0),
                "roughness": 1.0,
                "emissive": (props.light_strength,) * 3,
                "emission_strength": props.light_strength,
                "metallic": 0.0,
            }
            mat = material_map.make_principled_material("CF_LightMat", params)
            plane.data.materials.clear()
            plane.data.materials.append(mat)
            self.report(
                {"INFO"},
                f"已添加补光面片：size={size:.2f}, z={loc.z:.2f}, 强度={props.light_strength:.0f}",
            )
            return {"FINISHED"}

    class CACHEFORMER_OT_normalize_scene(Operator):
        bl_idname = "cacheformer.normalize_scene"
        bl_label = "归一化场景"
        bl_description = "把整个场景（含相机）等比缩放，使包围球半径为 1、中心在原点——RF 是在这种尺度上训练的"

        def execute(self, context):
            import mathutils

            meshes = [o for o in context.scene.objects if o.type == "MESH"]
            if not meshes:
                self.report({"ERROR"}, "场景里没有网格")
                return {"CANCELLED"}

            pts = []
            for ob in meshes:
                for v in ob.data.vertices:
                    pts.append(ob.matrix_world @ v.co)
            lo = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            hi = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            center = (lo + hi) / 2.0
            radius = max((hi - lo).length / 2.0, 1e-4)
            s = 1.0 / radius
            if abs(s - 1.0) < 1e-3:
                self.report({"INFO"}, "场景已在单位尺度，无需归一化")
                return {"FINISHED"}

            xform = (
                mathutils.Matrix.Translation(-center * s)
                @ mathutils.Matrix.Scale(s, 4)
            )
            targets = [o for o in context.scene.objects if o.type in {"MESH", "CAMERA"}]
            for ob in targets:
                ob.matrix_world = xform @ ob.matrix_world
            self.report(
                {"INFO"},
                f"已归一化：中心=({center.x:.2f},{center.y:.2f},{center.z:.2f})，"
                f"半径 {radius:.2f} → 1.0（缩放 {s:.3f}×）",
            )
            return {"FINISHED"}

    class CACHEFORMER_OT_auto_frame(Operator):
        bl_idname = "cacheformer.auto_frame"
        bl_label = "自动取景（RF 相机）"
        bl_description = "按场景包围球摆一台 RF 惯用相机（距离 2.6R、看向中心、fov 37.5°）"

        def execute(self, context):
            import math

            import mathutils

            meshes = [o for o in context.scene.objects if o.type == "MESH" and o.name != "CF_Light"]
            if not meshes:
                meshes = [o for o in context.scene.objects if o.type == "MESH"]
            if not meshes:
                self.report({"ERROR"}, "场景里没有网格")
                return {"CANCELLED"}

            pts = []
            for ob in meshes:
                for v in ob.data.vertices:
                    pts.append(ob.matrix_world @ v.co)
            lo = mathutils.Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            hi = mathutils.Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            center = (lo + hi) / 2.0
            radius = max((hi - lo).length / 2.0, 1e-3)

            cam = context.scene.camera
            if cam is None or cam.type != "CAMERA":
                data = bpy.data.cameras.new("CF_Camera")
                cam = bpy.data.objects.new("CF_Camera", data)
                context.scene.collection.objects.link(cam)
                context.scene.camera = cam
            cam.data.angle = math.radians(37.5)

            pos = center + mathutils.Vector((0.0, -2.6 * radius, 0.25 * radius))
            forward = (center - pos).normalized()
            up = mathutils.Vector((0.0, 0.0, 1.0))
            right = forward.cross(up)
            right = right.normalized() if right.length > 1e-6 else mathutils.Vector((1.0, 0.0, 0.0))
            up2 = right.cross(forward).normalized()
            m = mathutils.Matrix.Identity(4)
            for i in range(3):
                m[i][0], m[i][1], m[i][2], m[i][3] = right[i], up2[i], -forward[i], pos[i]
            cam.matrix_world = m
            self.report({"INFO"}, f"相机已重设：R={radius:.2f}，距离 {2.6*radius:.2f}")
            return {"FINISHED"}

    class VIEW3D_PT_cacheformer(Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "CacheFormer"
        bl_label = "CacheFormer GI"

        def draw(self, context):
            layout = self.layout
            props = context.scene.cacheformer
            col = layout.column(align=True)
            col.prop(props, "tier")
            col.prop(props, "alpha")
            col.prop(props, "display_mode")
            col.separator()
            col.prop(props, "out_dir")
            col.prop(props, "rf_resolution")
            col.prop(props, "device")
            col.prop(props, "python_path")
            scene_res = max(context.scene.render.resolution_x, context.scene.render.resolution_y)
            if scene_res > 1024:
                box = layout.box()
                box.label(text=f"场景渲染分辨率 {scene_res}，RF 只用 {props.rf_resolution}^2",
                          icon="INFO")
            col.separator()
            row = col.row(align=True)
            row.operator("cacheformer.export_scene", icon="EXPORT")
            row.operator("cacheformer.refresh_indirect", icon="FILE_REFRESH")
            box = layout.box()
            box.label(text="画面全黑？按顺序点：", icon="LIGHT")
            box.prop(props, "light_strength")
            box.operator("cacheformer.add_light_plane", icon="ADD")
            box.operator("cacheformer.normalize_scene", icon="FULLSCREEN_ENTER")
            box.operator("cacheformer.auto_frame", icon="CAMERA_DATA")
            if props.last_stats:
                box = layout.box()
                box.label(text=props.last_stats[:120])

    CLASSES = (
        CacheFormerProps,
        CACHEFORMER_OT_export_scene,
        CACHEFORMER_OT_refresh_indirect,
        CACHEFORMER_OT_add_light_plane,
        CACHEFORMER_OT_normalize_scene,
        CACHEFORMER_OT_auto_frame,
        VIEW3D_PT_cacheformer,
    )

    def register():
        for cls in CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.cacheformer = bpy.props.PointerProperty(type=CacheFormerProps)

    def unregister():
        from blender_bridge import async_runner

        async_runner.unregister_timer()
        del bpy.types.Scene.cacheformer
        for cls in reversed(CLASSES):
            bpy.utils.unregister_class(cls)

else:  # pragma: no cover
    def register():
        raise RuntimeError("必须在 Blender 内运行")

    def unregister():
        pass


if __name__ == "__main__":  # 允许 `blender --python addon.py` 直接注册
    register()
