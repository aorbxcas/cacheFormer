#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在**项目 venv**里跑 RF 推理（被 Blender 插件用子进程调用）。

为什么需要它：Blender 自带的 Python 没有 torch（实测 5.2.1 里 `import torch` 直接
ModuleNotFoundError），所以插件不能同进程推理。插件只负责"起子进程 + 等结果"，
真正的推理交给本脚本。

用法（由插件自动拼参数，也可手动跑）：
  python tools/run_rf_from_npz.py --npz tmp/out/scene_export.npz \
      --out tmp/out/gbuffer/neural.npy --resolution 256 --device cuda

输出：
  - `<out>`：HDR 图像，float32，[H,W,3]，线性空间
  - `<out 同目录>/neural_preview.png`：tonemap 后的预览
  - 标准输出最后一行：`RESULT {json}`，供插件解析
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# 必须在 import torch 之前设置：缓解碎片化导致的 OOM（8 GB 卡上很关键；Windows 不支持该选项）
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# RenderFormer 是按 256^2/512^2 训练的；再大既没意义也会直接 OOM（2560^2 实测要 3.5 GiB 单次分配）
MAX_RESOLUTION = 512


def _render(rf, device, dtype, tensors, resolution: int):
    import torch

    tris, tex, vn, mask, c2w, fov = tensors
    with torch.no_grad():
        img, info = rf.render(
            triangles=tris, texture=tex, mask=mask, vn=vn, c2w=c2w, fov=fov,
            resolution=resolution, torch_dtype=dtype, return_vi_cache_info=True,
        )
    return img, info


def _resolve_out(path: Path) -> tuple[Path, str]:
    """确认目标路径可写；不可写就退到系统临时目录，返回 (最终路径, 提示)。

    覆盖三种失败：目录建不出来（权限）、目录存在但本进程无写权限、探针文件被占用。
    """
    import tempfile

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        probe = path.parent / ".cf_write_probe"
        probe.write_bytes(b"0")
        probe.unlink()
        return path, ""
    except OSError as e:
        fallback = Path(tempfile.gettempdir()) / "cacheformer" / path.name
        try:
            fallback.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return fallback, (
            f"[warn] 目标目录不可写（{e}）；已改写到 {fallback}。"
            "常见原因：杀毒/受控文件夹访问拦截 python.exe、目录只读、或被其他程序占用"
        )


def _save_npy_robust(path: Path, arr) -> tuple[Path, str]:
    """健壮地写 npy：先写临时文件再原子替换，遇到锁/权限问题重试并给出替代文件名。

    为什么需要：Windows 上 `np.save` 用 `open(..., 'wb')` 直接覆盖，如果目标文件正被
    杀毒/预览/上一个进程占用，会抛 PermissionError（Errno 13，底层可能是 WinError 5 或 32）。
    这里改成"写 .tmp → os.replace"，失败则退避重试，最后退到带时间戳的文件名并明确告知。
    """
    import os
    import time as _time

    tmp = path.with_name(path.name + ".tmp")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, path)
            return path, ""
        except (PermissionError, OSError) as e:  # noqa: PERF203
            last_err = e
            _time.sleep(0.4 * (attempt + 1))
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    # 目标文件被占用：换一个名字，保证结果不丢
    alt = path.with_name(f"{path.stem}_{_time.strftime('%Y%m%d_%H%M%S')}{path.suffix}")
    try:
        np.save(alt, arr)
    except OSError:
        raise RuntimeError(
            f"无法写入 {path}（{last_err}）。请检查：目标目录是否只读、文件是否被其他程序占用、"
            "或是否被杀毒软件/受控文件夹访问拦截"
        ) from last_err
    return alt, (f"[warn] 写入 {path} 失败（{last_err}），已改写到 {alt}；"
                 "建议换一个导出目录，或关闭对该文件的占用后重试")


def main() -> int:
    ap = argparse.ArgumentParser(description="npz → RF 推理 → npy")
    ap.add_argument("--npz", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--model_id", type=str, default="microsoft/renderformer-v1.1-swin-large")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--precision", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()

    import torch

    from renderformer.pipelines.rendering_pipeline import RenderFormerRenderingPipeline

    t0 = time.perf_counter()

    # 先做一次写探针：如果目标目录对**本进程**不可写（常见于杀毒/受控文件夹访问），
    # 立刻退到系统临时目录，避免白等 30 秒渲染完才发现写不进去。
    out_path, out_note = _resolve_out(Path(args.out))
    if out_note:
        print(out_note)

    data = np.load(args.npz)
    tris = torch.from_numpy(data["triangles"]).float().unsqueeze(0)
    tex = torch.from_numpy(data["texture"]).float().unsqueeze(0)
    vn = torch.from_numpy(data["vn"]).float().unsqueeze(0)
    mask = torch.from_numpy(data["mask"]).bool().unsqueeze(0)
    c2w = torch.from_numpy(data["c2w"]).float()
    if c2w.dim() == 3:
        c2w = c2w.unsqueeze(0)
    fov = torch.from_numpy(np.asarray(data["fov"]).reshape(-1, 1)).float().unsqueeze(0)
    n_tris = int(tris.shape[1])
    # 诊断：RF 的 irradiance 通道承担"自发光/环境项"，全 0 意味着场景在 RF 眼里没有光源
    irr_max = float(np.asarray(data["texture"])[:, 10:13].max())
    if irr_max <= 1e-6:
        print("[warn] 场景 irradiance 全为 0（没有自发光面），RF 会输出接近全黑的图；"
              "请在场景里加一块 Emission 面片")
    elif irr_max < 1.0:
        print(f"[warn] irradiance 峰值仅 {irr_max:.3g}，可能偏暗（参考场景灯面常用 1e2~1e3）")
    del data  # 及时释放 npz 里的临时数组

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision]
    if device.type == "cpu" and dtype != torch.float32:
        print(f"[warn] CPU 上不支持 {args.precision}，改用 fp32")
        dtype = torch.float32

    res = int(args.resolution)
    if res > MAX_RESOLUTION:
        print(f"[warn] 请求分辨率 {res} 超过 RF 的建议上限，自动降到 {MAX_RESOLUTION}"
              f"（RF 按 256^2/512^2 训练，更高分辨率既慢又会 OOM）")
        res = MAX_RESOLUTION

    rf = RenderFormerRenderingPipeline.from_pretrained(args.model_id).to(device)
    tensors = (
        tris.to(device), tex.to(device), vn.to(device), mask.to(device),
        c2w.to(device), fov.to(device),
    )

    attempts = [res]
    if res > 256:
        attempts.append(256)
    if res > 128:
        attempts.append(128)
    img, info, used = None, {}, res
    for attempt in attempts:
        try:
            img, info = _render(rf, device, dtype, tensors, attempt)
            used = attempt
            if attempt != res:
                print(f"[warn] {res}^2 显存不足，已回退到 {attempt}^2")
            break
        except torch.cuda.OutOfMemoryError:
            print(f"[warn] {attempt}^2 触发 CUDA OOM，清空缓存后重试更小分辨率")
            torch.cuda.empty_cache()
            continue
    if img is None:
        raise RuntimeError(
            f"RF 在 {device} 上无法完成渲染（尝试过 {attempts}）。"
            f"请减少三角数（当前 {n_tris}）或改用 device=cpu。"
        )

    # RF 返回 BHWC：[B, nv, H, W, 3]，直接取第一视图
    arr = img[0, 0].float().cpu().numpy()
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise RuntimeError(f"意外的输出形状: {arr.shape}")
    out, note = _save_npy_robust(out_path, arr)
    if note:
        print(note)

    # 预览 PNG（Reinhard + sRGB）
    try:
        from PIL import Image

        y = arr / (1.0 + np.clip(arr, 0, None))
        y = np.clip(y, 0, 1) ** (1 / 2.2)
        Image.fromarray((y * 255).astype(np.uint8)).save(out.with_name(out.stem + "_preview.png"))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 预览图失败: {e}")

    result = {
        "shape": list(arr.shape),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "device": str(device),
        "resolution": int(used),
        "requested_resolution": int(args.resolution),
        "triangles": n_tris,
        "vi_cache_hit": bool(info.get("vi_cache_hit", False)),
        "out": str(out),
    }
    print("RESULT " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
