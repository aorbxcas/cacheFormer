# -*- coding: utf-8 -*-
"""材质映射：Principled BSDF（以及 scene JSON 的材质配置）→ RF 的 13 通道 texture patch。

RF 的 texture 是**逐三角形**的 32×32 patch（仓库里用三角片占位，未做真实 UV 采样），
所以在桥接层里：
  - diffuse   ← 材质 base color（或网格颜色属性，若有）
  - specular  ← Principled 的 "Specular IOR Level"（4.x+）/ "Specular"（3.x）
  - roughness ← Principled roughness
  - normal    ← 常数 (0.5, 0.5, 1.0)（与 to_h5 一致：不做切线空间法线贴图）
  - irradiance← emission color × strength（作为自发光/辐照项）

这些参数既可能来自 .blend 里的节点，也可能来自 scene JSON（无 .blend 时的回退路径），
两条路径都收敛到同一个 dict，便于对比。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

CHANNELS = 13
TEXTURE_SIZE = 32


def _socket_default(node, *names, default=None):
    """按名字依次尝试取 Principled 输入口的默认值（不同版本名字不同）。"""
    for name in names:
        sock = node.inputs.get(name)
        if sock is not None:
            try:
                v = sock.default_value
            except AttributeError:
                continue
            if hasattr(v, "__len__"):
                return tuple(float(x) for x in v)
            return float(v)
    return default


def params_from_principled(material) -> Dict[str, Any]:
    """从 Blender 材质节点里读 Principled 参数。

    找不到 Principled 时退化为"漫反射 = 视口颜色"，保证不崩。
    """
    out: Dict[str, Any] = {
        "diffuse": (0.8, 0.8, 0.8),
        "specular": (0.5, 0.5, 0.5),
        "roughness": 0.5,
        "emissive": (0.0, 0.0, 0.0),
        "emission_strength": 0.0,
        "metallic": 0.0,
        "source": "default",
    }
    if material is None or not material.use_nodes:
        if material is not None:
            c = material.diffuse_color
            out["diffuse"] = (float(c[0]), float(c[1]), float(c[2]))
            out["source"] = "viewport"
        return out

    node = None
    for n in material.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            node = n
            break
    if node is None:
        return out

    base = _socket_default(node, "Base Color", default=(0.8, 0.8, 0.8))
    rough = _socket_default(node, "Roughness", default=0.5)
    spec = _socket_default(
        node, "Specular IOR Level", "Specular", default=(0.5, 0.5, 0.5)
    )
    emis = _socket_default(node, "Emission Color", "Emission", default=(0.0, 0.0, 0.0))
    strength = _socket_default(node, "Emission Strength", default=0.0)
    metal = _socket_default(node, "Metallic", default=0.0)

    if isinstance(base, tuple):
        # Blender 的 Base Color 是**线性光**，RF 训练数据是 sRGB 编码值 → 需转换，
        # 否则从 .blend 导出的场景整体偏暗（实测 absL1 从 4e-4 恶化到 0.15）。
        out["diffuse"] = tuple(float(x) for x in linear_to_srgb(base[:3]))
    if isinstance(emis, tuple):
        # 自发光是**强度**，不是颜色：RF 的 irradiance 通道要的是 emission_color × strength
        # （cbox 的灯面 emissive=5000，必须原样保留，不能被 sRGB 转换 clamp 到 1）。
        s = float(strength) if strength is not None else 1.0
        out["emissive"] = tuple(float(x) * s for x in emis[:3])
    if isinstance(spec, tuple):
        # 单值 specular → 三通道同值；Blender 的 specular 量级是 0–1（IOR 映射后），
        # RF 侧期望 0–1 的反射率，这里直接沿用并 clamp。
        out["specular"] = tuple(float(min(max(x, 0.0), 1.0)) for x in spec[:3])
    else:
        out["specular"] = (float(min(max(spec, 0.0), 1.0)),) * 3
    out["roughness"] = float(rough)
    out["emission_strength"] = float(strength)
    out["metallic"] = float(metal)
    out["source"] = "principled"
    return out


def params_from_json(material_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """从 scene JSON 的 material 配置读参数（与 `to_h5.py` 同一来源）。"""
    diffuse = material_cfg.get("diffuse", [0.8, 0.8, 0.8])
    specular = material_cfg.get("specular", [0.5, 0.5, 0.5])
    emissive = material_cfg.get("emissive", [0.0, 0.0, 0.0])
    return {
        "diffuse": tuple(float(x) for x in list(diffuse)[:3]),
        "specular": tuple(float(x) for x in list(specular)[:3]),
        "roughness": float(material_cfg.get("roughness", 0.5)),
        "emissive": tuple(float(x) for x in list(emissive)[:3]),
        "emission_strength": 1.0 if any(float(x) > 0 for x in list(emissive)[:3]) else 0.0,
        "metallic": 0.0,
        "source": "json",
    }


def make_principled_material(name: str, params: Dict[str, Any]):
    """按参数创建 Principled 材质（无 .blend 时的建场景路径）。"""
    import bpy

    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    def set_in(names, value):
        for nm in names:
            s = bsdf.inputs.get(nm)
            if s is not None:
                s.default_value = value
                return

    rgba = (*srgb_to_linear(params["diffuse"]).tolist(), 1.0)
    set_in(("Base Color",), rgba)
    set_in(("Roughness",), float(params["roughness"]))
    spec = params["specular"]
    set_in(("Specular IOR Level",), float(spec[0]))
    set_in(("Specular",), float(spec[0]))
    # 自发光：HDR 强度（如 5000）放进 strength，颜色归一化到 1，
    # 这样 Principled 能表达超过 1 的亮度，导出时用 color×strength 还原。
    emis = [float(x) for x in params["emissive"]]
    peak = max(emis) if emis else 0.0
    if peak > 1.0:
        set_in(("Emission Color", "Emission"), (1.0, 1.0, 1.0, 1.0))
        set_in(("Emission Strength",), peak)
    else:
        lin = srgb_to_linear(emis).tolist()
        set_in(("Emission Color", "Emission"), (*lin, 1.0))
        set_in(("Emission Strength",), 1.0 if peak > 0 else 0.0)
    set_in(("Metallic",), float(params.get("metallic", 0.0)))
    return mat


def linear_to_srgb(x):
    """Blender 颜色属性是线性光，而 RF 训练数据是 sRGB 编码的 0–1，需转换。"""
    import numpy as np

    y = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def srgb_to_linear(x):
    """`linear_to_srgb` 的逆：把 scene JSON / 贴图里的 sRGB 值转成 Blender 的线性值。"""
    import numpy as np

    y = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return np.where(y <= 0.04045, y / 12.92, np.power((y + 0.055) / 1.055, 2.4))


def texture_patch(
    params: Dict[str, Any],
    size: int = TEXTURE_SIZE,
    diffuse_override: Optional[tuple] = None,
) -> "Any":
    """生成单三角形的 13 通道 32×32 patch（float32，形状 [13,size,size]）。

    仓库的 patch 约定：`[..., 13, 32, 32]`，其中非 UV 区域被 mask 成 0。
    这里为了与 `to_h5` 对齐，同样用"上三角 + 对角线"的掩码。
    """
    import numpy as np

    size = int(size)
    mask = np.zeros((size, size), dtype=bool)
    x, y = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    mask[x + y <= size] = True

    diffuse = np.asarray(diffuse_override if diffuse_override is not None else params["diffuse"],
                         dtype=np.float32).reshape(1, 3)
    specular = np.asarray(params["specular"], dtype=np.float32).reshape(1, 3)
    roughness = np.asarray([params["roughness"]], dtype=np.float32).reshape(1, 1)
    normal = np.asarray([[0.5, 0.5, 1.0]], dtype=np.float32)
    irradiance = np.asarray(params["emissive"], dtype=np.float32).reshape(1, 3)

    one = np.concatenate([diffuse, specular, roughness, normal, irradiance], axis=1)  # [1,13]
    patch = np.repeat(one[:, :, None, None], size, axis=2).repeat(size, axis=3)  # [1,13,s,s]
    patch[:, :, ~mask] = 0.0
    return patch[0]
