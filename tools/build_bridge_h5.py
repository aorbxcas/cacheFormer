#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 Blender 桥接导出的 `.npz` 转成项目统一使用的 `.h5`。

为什么需要这一步：Blender 自带的 Python 没有 h5py，所以桥接层先写 npz，
再由本脚本（在项目 venv 里跑）转 h5，格式与 `scene_processor/to_h5.py` 完全一致。

用法：
  python tools/build_bridge_h5.py --npz tmp/bridge_test/cbox/scene_export.npz \
      --out tmp/c1_scenes/cbox_bridge.h5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="npz(bridge) → h5")
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--no-compress", action="store_true")
    args = ap.parse_args()

    src = Path(args.npz)
    if not src.is_file():
        raise SystemExit(f"找不到 {src}")
    data = np.load(src)
    required = ("triangles", "vn", "texture", "mask", "c2w", "fov")
    missing = [k for k in required if k not in data]
    if missing:
        raise SystemExit(f"npz 缺少字段 {missing}")

    tris = data["triangles"].astype(np.float32)
    vn = data["vn"].astype(np.float32)
    tex = data["texture"].astype(np.float16)
    mask = data["mask"].astype(bool)
    c2w = data["c2w"].astype(np.float32)
    fov = data["fov"].astype(np.float32)

    if tris.shape[1:] != (3, 3):
        raise SystemExit(f"triangles 形状异常 {tris.shape}")
    if tex.shape[1] != 13:
        raise SystemExit(f"texture 通道数 {tex.shape[1]} != 13")
    if not np.isfinite(tris).all() or not np.isfinite(vn).all():
        raise SystemExit("triangles/vn 含 NaN/Inf")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import h5py

    kw = {} if args.no_compress else {"compression": "gzip", "compression_opts": 9}
    with h5py.File(out, "w") as f:
        f.create_dataset("triangles", data=tris, **kw)
        f.create_dataset("vn", data=vn, **kw)
        f.create_dataset("texture", data=tex, **kw)
        f.create_dataset("c2w", data=c2w, **kw)
        f.create_dataset("fov", data=fov, **kw)
        f.attrs["source_npz"] = str(src)
        f.attrs["mask_true"] = int(mask.sum())
        side = src.with_suffix(".json")
        if side.is_file():
            f.attrs["bridge_meta"] = side.read_text(encoding="utf-8")

    print(f"[h5] 写出 {out}  tris={tris.shape[0]}  texture={tex.shape}  "
          f"size={out.stat().st_size/1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
