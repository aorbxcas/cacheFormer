#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""针对"动画"的对比图：帧序列 + 逐帧误差曲线。

上：材质动画（cbox / roughness_fast）的 6 帧对照，上排 CacheFormer、下排剪枝管线，
    每列标注该帧的 absL1（刷新帧为 0，误差只出现在跳过帧）。
下：三类动画的逐帧 absL1 曲线（相机运动 / 材质动画 / 组合动态），
    竖线标出剪枝管线实际触发刷新的帧。

用法：python tools/make_animation_figure.py [--out out/report_figs/fig6_animation.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "compare_multi_dynamic_vs_cf" / "cbox"
FONT = "C:/Windows/Fonts/msyh.ttc"

CASE = "roughness_fast"          # 材质动画
FRAMES = [1, 2, 5, 6, 7, 12]     # 混合刷新帧与跳过帧
CURVES = [("orbit_only", "相机运动", (31, 119, 180)),
          ("roughness_fast", "材质动画", (214, 39, 40)),
          ("combined", "组合动态", (44, 160, 44))]


def _font(size: int):
    for path in (FONT, "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load(case: str) -> dict:
    return json.loads((BASE / case / "report.json").read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="动画对比图")
    ap.add_argument("--out", type=str, default="out/report_figs/fig6_animation.png")
    args = ap.parse_args()

    W, H = 1080, 900
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_title, f_cap, f_small, f_tiny = _font(22), _font(16), _font(13), _font(11)

    d.text((28, 16), "动画序列上的表现：误差只出现在“跳过帧”，刷新帧归零", fill=(25, 25, 25), font=f_title)

    # ---------------- 上：帧序列 ----------------
    report = _load(CASE)
    abs_l1 = report["per_frame_abs_l1"]
    n_refresh = sum(1 for f in report["pruned"]["frames"] if f.get("refreshed"))
    tile, pad, top = 150, 10, 62
    label_w = 138
    for r, method in enumerate(("cacheformer", "pruned")):
        y = top + r * (tile + 34)
        d.text((16, y + tile // 2 - 8), "CacheFormer" if r == 0 else "剪枝管线",
               fill=(30, 30, 30), font=f_cap)
        for c, fi in enumerate(FRAMES):
            p = BASE / CASE / method / f"frame_{fi:02d}.png"
            x = label_w + c * (tile + pad)
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS)
                canvas.paste(im, (x, y))
            d.rectangle([x, y, x + tile, y + tile], outline=(90, 90, 90), width=1)
            if r == 0:
                d.text((x + 4, y - 18), f"帧 {fi}", fill=(30, 30, 30), font=f_small)
                d.text((x + 4, y + tile + 4), f"absL1={abs_l1[fi-1]:.4f}",
                       fill=(150, 40, 40) if abs_l1[fi-1] > 0 else (90, 90, 90), font=f_tiny)
    d.text((label_w, top + 2 * (tile + 34) - 2),
           f"材质动画（cbox / {CASE}）：配置 R=3，实际 {n_refresh}/{len(report["pruned"]["frames"])} 帧触发刷新；刷新帧与 CF 逐位一致（absL1=0），"
           f"跳过帧误差 ≤ {max(abs_l1):.4f}", fill=(70, 70, 70), font=f_small)

    # ---------------- 下：逐帧误差曲线 ----------------
    left, right = 90, W - 40
    ctop, cbot = 470, 830
    ymax = 0.045
    d.rectangle([left, ctop, right, cbot], outline=(60, 60, 60), width=1)
    for gy in range(0, 6):
        y = cbot - (cbot - ctop) * gy / 5
        d.line([left, y, right, y], fill=(225, 225, 225))
        d.text((left - 46, y - 7), f"{ymax * gy / 5:.3f}", fill=(60, 60, 60), font=f_tiny)
    n = 12
    for i in range(n):
        x = left + (right - left) * i / (n - 1)
        d.line([x, cbot, x, cbot + 4], fill=(60, 60, 60))
        d.text((x - 8, cbot + 8), f"{i+1}", fill=(60, 60, 60), font=f_tiny)
    d.text(((left + right) // 2 - 20, cbot + 28), "帧序号", fill=(40, 40, 40), font=f_small)
    d.text((left - 60, ctop - 26), "absL1", fill=(40, 40, 40), font=f_small)

    for case, label, color in CURVES:
        rep = _load(case)
        ys = rep["per_frame_abs_l1"]
        pts = []
        for i, v in enumerate(ys):
            x = left + (right - left) * i / (n - 1)
            y = cbot - (cbot - ctop) * min(v, ymax) / ymax
            pts.append((x, y))
        d.line(pts, fill=color, width=2)
        for (x, y), v in zip(pts, ys):
            r = 3 if v > 0 else 2
            d.ellipse([x - r, y - r, x + r, y + r], fill=color)
        # 图例
        lx, ly = right - 250, ctop + 12 + 22 * CURVES.index((case, label, color))
        d.line([lx, ly + 7, lx + 26, ly + 7], fill=color, width=3)
        d.text((lx + 32, ly), f"{label}（mean {sum(ys)/len(ys):.4f}）", fill=(40, 40, 40), font=f_small)

    # 刷新帧竖线（以材质动画为例）
    rep = _load(CASE)
    for i, f in enumerate(rep["pruned"]["frames"]):
        if f.get("refreshed"):
            x = left + (right - left) * i / (n - 1)
            d.line([x, ctop, x, cbot], fill=(255, 200, 200))
    d.text((left + 8, ctop + 8), "浅红竖线 = 该帧触发了 RF 刷新（误差归零）", fill=(170, 90, 90), font=f_tiny)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[ok] {out}  ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
