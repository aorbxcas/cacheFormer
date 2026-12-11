#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建/校验场景 H5（对应 3.3(b)：room / tree 失败案例必须先有场景）。

仓库 `scene_processor/convert_scene.py` 已经做了 JSON -> mesh -> h5，但没有批量入口，
且 `tmp/c1_scenes/` 里缺少 room / tree，导致 ICASSP 表 3 的失败案例无法复现。

用法：
  python tools/build_scene_h5.py --check-only                 # 校验现有场景
  python tools/build_scene_h5.py --scenes room,tree           # 构建缺失场景
  python tools/build_scene_h5.py --scenes room --force        # 强制重建
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_KEYS = ("triangles", "texture", "vn", "c2w", "fov")


def _verify(h5_path: Path) -> Dict[str, object]:
    """校验 H5 结构与数值健康度，返回摘要（失败抛异常）。"""
    import h5py
    import numpy as np

    if not h5_path.is_file():
        raise FileNotFoundError(h5_path)
    with h5py.File(h5_path, "r") as f:
        missing = [k for k in EXPECTED_KEYS if k not in f]
        if missing:
            raise ValueError(f"{h5_path} 缺少字段 {missing}")
        tri = f["triangles"][:]
        tex = f["texture"]
        vn = f["vn"][:]
        c2w = f["c2w"][:]
        fov = f["fov"][:]
        if tri.ndim != 3 or tri.shape[1:] != (3, 3):
            raise ValueError(f"triangles 形状异常 {tri.shape}，应为 (T,3,3)")
        if tri.shape != vn.shape:
            raise ValueError(f"triangles/vn 形状不一致 {tri.shape} vs {vn.shape}")
        if tex.ndim != 4 or tex.shape[1] != 13:
            raise ValueError(f"texture 形状异常 {tex.shape}，应为 (T,13,32,32)")
        if tex.shape[0] != tri.shape[0]:
            raise ValueError(f"texture 与 triangles 数量不一致 {tex.shape[0]} vs {tri.shape[0]}")
        if c2w.shape[1:] != (4, 4):
            raise ValueError(f"c2w 形状异常 {c2w.shape}")
        step = max(1, tex.shape[0] // 64)
        for name, arr in (
            ("triangles", tri),
            ("texture", tex[::step]),
            ("vn", vn),
            ("c2w", c2w),
        ):
            if not np.isfinite(np.asarray(arr, dtype=np.float32)).all():
                raise ValueError(f"{name} 含 NaN/Inf")
    return {
        "tris": int(tri.shape[0]),
        "texture": tuple(tex.shape),
        "cameras": int(c2w.shape[0]),
        "fov": [float(x) for x in np.asarray(fov).reshape(-1)[:3]],
        "size_mb": round(h5_path.stat().st_size / 1e6, 2),
    }


def _build(scene: str, out_dir: Path, force: bool) -> Path:
    json_path = ROOT / "examples" / f"{scene}.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"缺少场景定义 {json_path}")
    h5_path = out_dir / f"{scene}.h5"
    if h5_path.is_file() and not force:
        print(f"[h5] 已存在，跳过：{h5_path}（--force 可重建）")
        return h5_path
    mesh_path = ROOT / "tmp" / "scene_mesh" / f"{scene}.obj"
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scene_processor" / "convert_scene.py"),
        str(json_path),
        "--mesh_path",
        str(mesh_path),
        "--output_h5_path",
        str(h5_path),
    ]
    print(f"[h5] 构建 {scene}: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT / "scene_processor"), check=True)
    return h5_path


def main() -> int:
    ap = argparse.ArgumentParser(description="构建/校验场景 H5")
    ap.add_argument("--scenes", type=str, default="room,tree")
    ap.add_argument("--out_dir", type=str, default="tmp/c1_scenes")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: List[str] = [s.strip() for s in args.scenes.split(",") if s.strip()]
    if args.check_only:
        targets = [p.stem for p in sorted(out_dir.glob("*.h5"))]
        print(f"[h5] 校验 {len(targets)} 个场景：{targets}")

    ok, bad = [], []
    for scene in targets:
        h5 = out_dir / f"{scene}.h5"
        try:
            if not args.check_only:
                h5 = _build(scene, out_dir, args.force)
            info = _verify(h5)
            ok.append(scene)
            print(
                f"[h5] OK   {scene}: tris={info['tris']} texture={info['texture']} "
                f"cameras={info['cameras']} fov={info['fov']} {info['size_mb']} MB"
            )
        except Exception as e:  # noqa: BLE001
            bad.append((scene, str(e)))
            print(f"[h5] FAIL {scene}: {e}")

    print(f"\n[h5] 通过 {len(ok)} / 失败 {len(bad)}")
    if bad:
        print("[h5] 失败清单：")
        for s, e in bad:
            print(f"  - {s}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
