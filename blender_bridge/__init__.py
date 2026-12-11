# -*- coding: utf-8 -*-
"""Blender 桥接层：把编辑器场景导出成 RenderFormer 能吃的张量与 GBuffer。

设计要点（对应论文 4.2 / 4.3）：
  - **不依赖 bpy_helper**：只依赖 Blender 自带的 bpy + numpy，装插件即可用；
  - 桥接层分成三块：
      scene_exporter  场景 → triangles / vn / texture(13 通道) / mask + 相机
      gbuffer_exporter  Eevee pass → depth / normal / albedo / direct 等 numpy 数组
      compositor       线性空间合成 L = D + α·I（色调映射交给引擎）
  - 所有函数都是**纯函数式**的：传入 bpy 对象、返回 numpy，便于在 headless 脚本与
    插件面板里复用，也便于单元测试。

坐标系约定（与仓库 H5 / RenderFormer 一致）：
  - Blender 相机：本地 −Z 朝前、+Y 向上；
  - 世界：+Z 向上；`camera.matrix_world` 直接就是 c2w；
  - fov 用 `camera.data.angle`（角度制，方形分辨率下等价于垂直/水平）。

通道顺序（与 `scene_processor/to_h5.py` 一致，共 13 通道）：
  [diffuse(3), specular(3), roughness(1), normal(3), irradiance(3)]
"""

from __future__ import annotations

__all__ = ["scene_exporter", "material_map", "gbuffer_exporter", "compositor", "async_runner"]

__version__ = "0.1.0"
