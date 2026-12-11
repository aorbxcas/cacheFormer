# -*- coding: utf-8 -*-
"""CacheFormer GI Bridge —— Blender 插件入口（可安装包）。

这个文件是**安装壳**：Blender 只认 addon 包里的 `__init__.py` + `bl_info`。
真正的桥接实现留在仓库 `blender_bridge/` 里（因为要 import `renderformer` 的
Python 代码与 PyTorch，不能整体塞进 Blender 的 addons 目录）。

所以插件启动时做三件事：
  1. 读 AddonPreferences 里的 `repo_path`（默认指向本仓库）；
  2. 把它加进 `sys.path`；
  3. 委托 `blender_bridge.addon.register()` 注册面板与算子。

安装：
    Blender → Preferences → Add-ons → Install… → 选 cacheformer_gi_bridge.zip → 勾选启用
或命令行（本仓库已用这条路径装过）：
    blender -b --python-expr "bpy.ops.preferences.addon_install(filepath=r'...zip'); \
        bpy.ops.preferences.addon_enable(module='cacheformer_gi_bridge'); \
        bpy.ops.wm.save_userpref()"
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

bl_info = {
    "name": "CacheFormer GI Bridge",
    "author": "CacheFormer",
    "version": (0, 1, 1),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > CacheFormer",
    "description": "RenderFormer 场景桥接：导出张量/GBuffer，后台刷新间接光",
    "category": "Render",
}

# 默认仓库位置（安装时可改；也可用环境变量 CACHEFORMER_REPO 覆盖）
DEFAULT_REPO = r"D:\DevProject\ForkPro\cacheFormer"

try:
    import bpy
    from bpy.props import StringProperty
    from bpy.types import AddonPreferences
except Exception:  # pragma: no cover - 允许在 Blender 外做语法检查
    bpy = None
    AddonPreferences = object
    StringProperty = None


def _repo_from_prefs() -> Path:
    """取仓库路径：环境变量 > 插件偏好 > 默认值。"""
    env = os.environ.get("CACHEFORMER_REPO")
    if env and Path(env).is_dir():
        return Path(env)
    try:
        prefs = bpy.context.preferences.addons[__package__].preferences
        p = Path(bpy.path.abspath(prefs.repo_path))
        if p.is_dir():
            return p
    except Exception:
        pass
    return Path(DEFAULT_REPO)


def _ensure_repo_on_path() -> Path:
    root = _repo_from_prefs()
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


if bpy is not None:

    class CACHEFORMER_GI_ADDON_Preferences(AddonPreferences):
        bl_idname = __package__

        repo_path: StringProperty(
            name="仓库路径",
            description="包含 renderformer/ 与 blender_bridge/ 的目录",
            default=DEFAULT_REPO,
            subtype="DIR_PATH",
        )

        def draw(self, context):
            layout = self.layout
            layout.prop(self, "repo_path")
            root = Path(self.repo_path)
            ok = (root / "renderformer").is_dir() and (root / "blender_bridge").is_dir()
            box = layout.box()
            box.label(
                text=("仓库可用：" + str(root)) if ok else "仓库路径无效（找不到 renderformer/）",
                icon="CHECKMARK" if ok else "ERROR",
            )
            box.label(text="面板：3D 视图侧栏（N 键）→ CacheFormer")

    def register():
        bpy.utils.register_class(CACHEFORMER_GI_ADDON_Preferences)
        root = _ensure_repo_on_path()
        try:
            from blender_bridge import addon as core
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"无法从 {root} 导入 blender_bridge：{e}\n"
                "请在 Preferences → Add-ons → CacheFormer GI Bridge 里修正仓库路径"
            ) from e
        core.register()
        print(f"[cacheformer] 插件已注册，仓库路径 = {root}")

    def unregister():
        try:
            from blender_bridge import addon as core

            core.unregister()
        except Exception:  # pragma: no cover
            pass
        bpy.utils.unregister_class(CACHEFORMER_GI_ADDON_Preferences)

else:  # pragma: no cover

    def register():
        raise RuntimeError("必须在 Blender 内运行")

    def unregister():
        pass
