#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""挑几张效果好的 contact_sheet，配 report 数据，拼成一张"带数据的对比图"。

每行：左侧指标（场景/动态、加速比两种口径、absL1、刷新比例），右侧 6 帧动画条
（上排 CacheFormer、下排剪枝管线，均取自 out/.../contact_sheet.png 的左半部分）。

用法：python tools/make_case_grid.py [--out out/report_figs/fig7_cases.png]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "compare_multi_dynamic_vs_cf"
RESCORE = BASE / "rescore" / "RESCORE.csv"
FONT = "C:/Windows/Fonts/msyh.ttc"

# 挑"效果好"的：加速高 + 误差小 + 动态类型互补
CASES = [
    ("veach-mis", "orbit_only", "相机轨道，场景静；质量最好"),
    ("crystals", "fov_sweep", "FOV 扫掠，小场景"),
    ("shader-ball", "orbit_only", "高光材质，相机运动"),
    ("cbox", "roughness_fast", "材质动画（每 3 帧改粗糙度）"),
    ("cbox", "orbit_only", "同场景基线，口径差异最明显"),
]

STRIP_W, STRIP_H = 840, 280
LEFT_W, ROW_PAD = 250, 34


def _font(size: int):
    for path in (FONT, "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> int:
    ap = argparse.ArgumentParser(description="带数据的 contact_sheet 对比图")
    ap.add_argument("--out", type=str, default="out/report_figs/fig7_cases.png")
    args = ap.parse_args()

    rows = {}
    with open(RESCORE, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["scene"], r["dynamic"])] = r

    W = LEFT_W + STRIP_W + 60
    H = 96 + len(CASES) * (STRIP_H + ROW_PAD) + 70
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_title, f_case, f_num, f_tiny = _font(23), _font(17), _font(14), _font(12)

    d.text((28, 16), "CacheFormer vs 质量锁定剪枝：五个代表性用例（含逐帧误差）",
           fill=(24, 24, 24), font=f_title)
    d.text((28, 50), "每行右侧为 6 帧动画条：上排 CacheFormer、下排剪枝；加速比给“旧口径 → 稳态合成”两种读法",
           fill=(95, 95, 95), font=f_tiny)

    for i, (scene, dyn, note) in enumerate(CASES):
        y = 96 + i * (STRIP_H + ROW_PAD)
        r = rows.get((scene, dyn))
        sheet = BASE / scene / dyn / "contact_sheet.png"
        if sheet.is_file():
            im = Image.open(sheet).convert("RGB")
            half = im.crop((0, 0, im.width // 2, im.height))  # 左 6 帧
            im = half.resize((STRIP_W, STRIP_H), Image.LANCZOS)
            canvas.paste(im, (LEFT_W, y))
            d.rectangle([LEFT_W, y, LEFT_W + STRIP_W, y + STRIP_H], outline=(70, 70, 70), width=1)

        # 左侧指标
        d.text((28, y + 2), f"{scene} / {dyn}", fill=(20, 20, 20), font=f_case)
        d.text((28, y + 28), note, fill=(110, 110, 110), font=f_tiny)
        if r:
            old = float(r["speedup_old"])
            model = float(r["speedup_model"])
            absl1 = float(r["absL1_mean"])
            ratio = float(r["refresh_ratio"]) * 100
            d.text((28, y + 58), f"加速 {old:.2f}× → {model:.2f}×",
                   fill=(190, 30, 30) if model >= 2.0 else (60, 60, 60), font=f_num)
            d.text((28, y + 82), f"absL1 {absl1:.4f}", fill=(40, 40, 40), font=f_num)
            d.text((28, y + 106), f"刷新 {ratio:.0f}%", fill=(40, 40, 40), font=f_num)
        else:
            d.text((28, y + 58), "缺数据", fill=(190, 30, 30), font=f_num)

    d.text((28, H - 52),
           "口径说明：左值为全部帧均值（含首帧分配，偏保守）；右值为按刷新比例合成的稳态单帧成本口径。"
           "absL1 是相对 CacheFormer 的误差，闸门 0.08。",
           fill=(110, 110, 110), font=f_tiny)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[ok] {out} ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
