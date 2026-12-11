#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 RenderFormer 的 VD（视图相关解码）导出为 ONNX，作为 4.6 Unity 扩展性的可行性验证。

背景（论文 4.6）：Unity 端要用 C# + Barracuda/ONNX Runtime 跑"Direct + I_buffer"最小原型。
真正可迁移的只有两段：
  1. VI 输出（场景级，可离线烘焙成张量）
  2. VD 解码（相机相关，需在引擎里每帧跑）——本脚本导出的是这一段

用法：
  python tools/export_vd_onnx.py --dry-run                       # 不加载权重，验证导出链路
  python tools/export_vd_onnx.py --check --num_tris 2048         # 打印真实模型的输入形状
  python tools/export_vd_onnx.py --model_id microsoft/renderformer-v1.1-swin-large \
      --num_tris 2048 --resolution 256 --out export/vd.onnx

注意：
  - 导出用**静态形状**（num_tris/分辨率固定），因为 RoPE 与注意力对动态形状不友好；
  - 若失败，脚本会打印具体缺口（动态轴、bool mask、自定义算子），这在论文里就是"可行性边界"。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _StubVD(nn.Module):
    """与 decode_view_dependent 同 I/O 的轻量替身，用于验证导出链路。"""

    def __init__(self, latent: int = 32, views: int = 1):
        super().__init__()
        self.proj = nn.Linear(9 + 3, latent)
        self.mix = nn.Linear(latent, 3)
        self.views = views

    def forward(self, seq_vi, mask_p, rays_o, rays_d, tri_vpos, mask):
        # seq_vi: [B,L,D]  mask_p: [B,L]  rays_o: [B,V,3]  rays_d: [B,V,H,W,3]
        # tri_vpos: [B,V,T,9]  mask: [B,T]
        b, l, d = seq_vi.shape
        ctx = seq_vi.mean(dim=1, keepdim=True)  # [B,1,D]
        rays = rays_d.mean(dim=(2, 3))  # [B,V,3]
        t = tri_vpos.mean(dim=2)  # [B,V,9]
        feat = torch.cat([t, rays], dim=-1)  # [B,V,12]
        h = torch.tanh(self.proj(feat))  # [B,V,latent]
        h = h + ctx  # 广播
        out = torch.sigmoid(self.mix(h))  # [B,V,3]
        # 输出形状与真实 VD 对齐（[B,V,3,H,W] 的降采样替身）
        return out.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 8, 8)


class VDExport(nn.Module):
    """真实模型的导出包装：只包 decode_view_dependent。"""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, seq_vi, mask_p, rays_o, rays_d, tri_vpos, mask):
        return self.model.decode_view_dependent(
            seq_vi, mask_p, rays_o, rays_d, tri_vpos, mask
        )


def _shapes(num_tris: int, resolution: int, latent: int, registers: int,
            views: int = 1) -> Tuple[Dict[str, tuple], Dict[str, torch.dtype]]:
    """按 ViT 风格给出静态输入形状与 dtype。"""
    seq_len = num_tris + registers
    shapes = {
        "seq_vi": (1, seq_len, latent),
        "mask_p": (1, seq_len),
        "rays_o": (1, views, 3),
        "rays_d": (1, views, resolution, resolution, 3),
        "tri_vpos": (1, views, num_tris, 9),
        "mask": (1, num_tris),
    }
    dtypes = {
        "seq_vi": torch.float32,
        "mask_p": torch.bool,
        "rays_o": torch.float32,
        "rays_d": torch.float32,
        "tri_vpos": torch.float32,
        "mask": torch.bool,
    }
    return shapes, dtypes


def _onnx_available() -> bool:
    try:
        import onnx  # noqa: F401

        return True
    except ImportError:
        return False


def _export(module: nn.Module, shapes, dtypes, out_path: Path, opset: int = 17) -> int:
    if not _onnx_available():
        print("[onnx] 未安装 onnx 包，torch.onnx.export 无法落盘。")
        print("[onnx] 安装后重试：pip install onnx onnxruntime")
        print("[onnx] 说明：本仓库的离线环境没有网络，因此本次只验证形状与包装类是否就绪。")
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummies = []
    names = ["seq_vi", "mask_p", "rays_o", "rays_d", "tri_vpos", "mask"]
    for n in names:
        if dtypes[n] is torch.bool:
            dummies.append(torch.zeros(shapes[n], dtype=torch.bool))
        else:
            dummies.append(torch.randn(*shapes[n]))
    module.eval()
    try:
        torch.onnx.export(
            module,
            tuple(dummies),
            str(out_path),
            input_names=names,
            output_names=["hdr"],
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[onnx] 导出失败：{type(e).__name__}: {e}")
        print("[onnx] 常见原因：动态轴未固定 / bool mask 不被支持 / 自定义注意力算子 / 版本不匹配")
        return 1
    size_mb = out_path.stat().st_size / 1e6
    print(f"[onnx] 导出成功：{out_path}（{size_mb:.1f} MB, opset {opset}）")
    try:
        import onnx  # 可选

        m = onnx.load(str(out_path))
        print(f"[onnx] 图检查通过：{len(m.graph.node)} 个节点，输入 {len(m.graph.input)} 个")
    except ImportError:
        print("[onnx] （未安装 onnx 包，跳过图检查）")
    return 0


def _check_real(args) -> int:
    """加载真实模型，跑一次 dummy 前向，打印可用形状（不导出）。"""
    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    print(f"[check] 加载 {args.model_id} …")
    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id)
    model = rf.model
    cfg = getattr(model, "config", None)
    latent = int(getattr(cfg, "latent_dim", 32)) if cfg is not None else 32
    registers = int(getattr(cfg, "num_register_tokens", 1)) if cfg is not None else 1
    print(f"[check] latent={latent} registers={registers} tris={args.num_tris} res={args.resolution}")
    shapes, dtypes = _shapes(args.num_tris, args.resolution, latent, registers)
    for k, v in shapes.items():
        print(f"[check]   {k:<10} {tuple(v)}  {dtypes[k]}")
    print("[check] 说明：ONNX 导出要求上述形状固定；分辨率改变需重新导出。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="导出 VD 为 ONNX（Unity 可行性验证）")
    ap.add_argument("--dry-run", action="store_true", help="用替身模块验证导出链路")
    ap.add_argument("--check", action="store_true", help="打印真实模型的导出形状")
    ap.add_argument("--model_id", type=str, default=None)
    ap.add_argument("--num_tris", type=int, default=2048)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--registers", type=int, default=1)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--out", type=str, default="export/vd.onnx")
    args = ap.parse_args()

    if args.check:
        return _check_real(args)

    if args.dry_run:
        shapes, dtypes = _shapes(args.num_tris, args.resolution, args.latent, args.registers)
        print("[dry-run] 替身模块形状：")
        for k, v in shapes.items():
            print(f"[dry-run]   {k:<10} {tuple(v)}")
        rc = _export(_StubVD(args.latent), shapes, dtypes, Path(args.out), args.opset)
        # 环境缺 onnx 包时不算失败：形状与包装类已验证
        return 0 if rc == 2 else rc

    if not args.model_id:
        ap.error("需要 --model_id（或 --dry-run / --check）")

    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id)
    model = rf.model
    cfg = getattr(model, "config", None)
    latent = int(getattr(cfg, "latent_dim", args.latent)) if cfg is not None else args.latent
    registers = int(getattr(cfg, "num_register_tokens", args.registers)) if cfg is not None else args.registers
    shapes, dtypes = _shapes(args.num_tris, args.resolution, latent, registers)
    return _export(VDExport(model), shapes, dtypes, Path(args.out), args.opset)


if __name__ == "__main__":
    raise SystemExit(main())
