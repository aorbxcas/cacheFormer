#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 out/ablation/*/ablation.csv 汇总成一张消融总表（图片 + Markdown）。

用法：python tools/make_ablation_table.py
产出：out/report_figs/table2_ablation.png、out/ablation/ABLATION_ALL.md
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "out" / "ablation"
FONT = "C:/Windows/Fonts/msyh.ttc"

RUNS = [
    ("cbox", "cbox_main"),
    ("cbox（对照 R=1）", "cbox_r1"),
    ("cbox（occ_fill=none）", "cbox_nofill"),
    ("crystals", "crystals_main"),
]
COLS = [("场景 / 配置", 210), ("R", 42), ("warp", 84), ("刷新比", 74),
        ("刷新 ms", 84), ("跳过 ms", 84), ("单帧 ms", 84), ("vs RF", 76),
        ("vs CF", 76), ("absL1 均值", 96), ("absL1 最差", 96)]


def _font(size: int):
    for path in (FONT, "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    rows = []
    for label, d in RUNS:
        p = BASE / d / "ablation.csv"
        if not p.is_file():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append((label, r))
    if not rows:
        raise SystemExit("没有找到 ablation.csv，请先跑 tools/ablation_matrix.py")

    row_h, head_h = 34, 40
    width = sum(w for _, w in COLS) + 48
    height = head_h + row_h * len(rows) + 150
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    f_title, f_head, f_cell, f_note = _font(20), _font(13), _font(13), _font(12)

    d.text((24, 14), "表2  消融实验：刷新间隔 × warp 模式 × 填洞 × 场景（稳态口径，256²，12 帧）",
           fill=(24, 24, 24), font=f_title)

    x0, y0 = 24, 50
    d.rectangle([x0, y0, x0 + sum(w for _, w in COLS), y0 + head_h], fill=(238, 238, 238))
    x = x0
    for name, w in COLS:
        d.text((x + 6, y0 + 12), name, fill=(30, 30, 30), font=f_head)
        x += w
    d.line([x0, y0 + head_h, x0 + sum(w for _, w in COLS), y0 + head_h], fill=(80, 80, 80), width=2)

    for i, (label, r) in enumerate(rows):
        y = y0 + head_h + i * row_h
        if i % 2 == 1:
            d.rectangle([x0, y, x0 + sum(w for _, w in COLS), y + row_h], fill=(250, 250, 250))
        absl1 = float(r["absL1_vs_rf_mean"])
        worst = float(r["absL1_vs_rf_max"])
        cells = [
            label, r["refresh_every"], r["warp_mode"],
            f"{float(r['refresh_ratio'])*100:.0f}%",
            f"{float(r['refresh_ms']):.0f}",
            "—" if float(r["skip_ms"]) <= 0 else f"{float(r['skip_ms']):.1f}",
            f"{float(r['per_frame']):.0f}",
            f"{float(r['speedup_vs_rf']):.2f}×",
            f"{float(r['speedup_vs_cf']):.2f}×",
            f"{absl1:.4f}", f"{worst:.4f}",
        ]
        x = x0
        for (name, w), val in zip(COLS, cells):
            color = (35, 35, 35)
            if name == "absL1 最差" and worst >= 0.08:
                color = (200, 30, 30)
            elif name == "absL1 均值" and absl1 == 0.0:
                color = (20, 120, 60)
            if name in ("R", "刷新比", "刷新 ms", "跳过 ms", "单帧 ms", "vs RF", "vs CF",
                        "absL1 均值", "absL1 最差"):
                d.text((x + w - 8, y + 9), val, fill=color, font=f_cell, anchor="ra")
            else:
                d.text((x + 6, y + 9), val, fill=color, font=f_cell)
            x += w
        d.line([x0, y + row_h, x0 + sum(w for _, w in COLS), y + row_h], fill=(228, 228, 228))
    d.rectangle([x0, y0, x0 + sum(w for _, w in COLS), y0 + head_h + row_h * len(rows)],
                outline=(80, 80, 80), width=1)

    ny = y0 + head_h + row_h * len(rows) + 14
    notes = [
        "单帧 ms = 刷新比×刷新中位 + (1−刷新比)×跳过中位（稳态，已跳过前 2 帧）；vs RF 以“每帧完整 VI+VD”为基线，"
        "vs CF 以“VI 缓存 + 每帧 VD”为基线。",
        "红色 absL1 最差 = 该配置最差帧已越过 0.08 闸门（均值仍可能合格）；绿色 0.0000 = R=1 时与完整 RF 逐位一致。",
        "crystals 只跑了 R=3 两格，用于验证 warp 排序是否随场景翻转（结论：会翻转）。",
    ]
    for i, t in enumerate(notes):
        d.text((24, ny + 22 * i), t, fill=(95, 95, 95), font=f_note)

    out = ROOT / "out" / "report_figs" / "table2_ablation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[ok] {out} ({canvas.size[0]}x{canvas.size[1]})")

    md = ["| 场景/配置 | R | warp | 刷新比 | 刷新 ms | 跳过 ms | 单帧 ms | vs RF | vs CF | absL1 均值 | absL1 最差 |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, r in rows:
        md.append(
            f"| {label} | {r['refresh_every']} | {r['warp_mode']} | "
            f"{float(r['refresh_ratio'])*100:.0f}% | {float(r['refresh_ms']):.0f} | "
            f"{float(r['skip_ms']):.1f} | {float(r['per_frame']):.0f} | "
            f"{float(r['speedup_vs_rf']):.2f}× | {float(r['speedup_vs_cf']):.2f}× | "
            f"{float(r['absL1_vs_rf_mean']):.4f} | {float(r['absL1_vs_rf_max']):.4f} |"
        )
    (BASE / "ABLATION_ALL.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[ok] {BASE/'ABLATION_ALL.md'}")


if __name__ == "__main__":
    main()
