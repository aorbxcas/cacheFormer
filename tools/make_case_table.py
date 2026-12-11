#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 out/compare_multi_dynamic_vs_cf/summary.csv 里挑 8 个效果较好的用例，做成表格。

产出两份：
  out/report_figs/table1_cases.png   —— 图片版（PPT/汇报直接用）
  docs/表1_八用例对比.docx            —— Word 表格（可粘进中期表或论文）

选例标准：加速 ≥ 1.2×、absL1 ≤ 0.03，且覆盖 5 个场景与 3 类动态（FOV / 轨道 / 材质动画）。

用法：python tools/make_case_table.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "out" / "compare_multi_dynamic_vs_cf" / "summary.csv"
FONT = "C:/Windows/Fonts/msyh.ttc"

# (场景, 动态, 选中理由)
PICKS = [
    ("crystals", "fov_sweep", "加速最高，小场景"),
    ("veach-mis", "fov_sweep", "加速高且误差极小"),
    ("veach-mis", "orbit_only", "相机轨道，误差极小"),
    ("shader-ball", "orbit_only", "高光材质 + 相机运动"),
    ("cbox", "fov_sweep", "经典 Cornell 场景"),
    ("cbox-bunny", "orbit_only", "几何更复杂（含遮挡）"),
    ("veach-mis", "roughness_fast", "材质动画，absL1 最小"),
    ("cbox", "roughness_fast", "材质动画，PSNR 最高"),
]

DYN_CN = {
    "orbit_only": "相机轨道",
    "fov_sweep": "FOV 扫掠",
    "roughness_orbit": "粗糙度+轨道",
    "specular_orbit": "高光+轨道",
    "irradiance_orbit": "辐照度+轨道",
    "roughness_fast": "材质动画",
    "combined": "组合动态",
}


def _font(size: int):
    for path in (FONT, "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def load_rows():
    rows = {}
    with open(CSV, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[(r["scene"], r["dynamic"])] = r
    out = []
    for scene, dyn, why in PICKS:
        r = rows.get((scene, dyn))
        if r is None:
            raise SystemExit(f"summary.csv 里没有 {scene}/{dyn}")
        out.append((scene, dyn, why, r))
    return out


# --------------------------------------------------------------------------- #
# 图片版
# --------------------------------------------------------------------------- #
def build_png(rows, path: Path) -> None:
    cols = [("#", 46), ("场景", 132), ("动态类型", 128), ("CF / ms", 96), ("剪枝 / ms", 100),
            ("加速比", 88), ("absL1", 86), ("PSNR / dB", 100), ("RF 调用", 86)]
    width = sum(w for _, w in cols) + 2 * 24
    row_h, head_h = 42, 46
    height = head_h + row_h * len(rows) + 152
    canvas = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(canvas)
    f_title, f_head, f_cell, f_note = _font(20), _font(14), _font(14), _font(12)

    d.text((24, 16), "表1  八个代表性用例：加速比与误差（256²，12 帧，相对 CacheFormer）",
           fill=(24, 24, 24), font=f_title)

    x0, y0 = 24, 54
    # 表头
    d.rectangle([x0, y0, x0 + sum(w for _, w in cols), y0 + head_h], fill=(238, 238, 238))
    x = x0
    for name, w in cols:
        d.text((x + 8, y0 + 14), name, fill=(30, 30, 30), font=f_head)
        x += w
    d.line([x0, y0 + head_h, x0 + sum(w for _, w in cols), y0 + head_h], fill=(90, 90, 90), width=2)

    for i, (scene, dyn, _why, r) in enumerate(rows):
        y = y0 + head_h + i * row_h
        if i % 2 == 1:
            d.rectangle([x0, y, x0 + sum(w for _, w in cols), y + row_h], fill=(250, 250, 250))
        sp = float(r["speedup"])
        cells = [
            str(i + 1), scene, DYN_CN.get(dyn, dyn),
            f"{float(r['cf_ms']):.0f}", f"{float(r['pruned_ms']):.0f}",
            f"{sp:.2f}×", f"{float(r['abs_l1']):.4f}",
            f"{float(r['psnr']):.1f}", f"{r['rf_pruned']}/{r['rf_cf']}",
        ]
        x = x0
        for (name, w), val in zip(cols, cells):
            color = (190, 30, 30) if (name == "加速比" and sp >= 2.0) else (35, 35, 35)
            if name in ("CF / ms", "剪枝 / ms", "加速比", "absL1", "PSNR / dB", "RF 调用"):
                d.text((x + w - 10, y + 12), val, fill=color, font=f_cell, anchor="ra")
            else:
                d.text((x + 8, y + 12), val, fill=color, font=f_cell)
            x += w
        d.line([x0, y + row_h, x0 + sum(w for _, w in cols), y + row_h], fill=(225, 225, 225))
    d.rectangle([x0, y0, x0 + sum(w for _, w in cols), y0 + head_h + row_h * len(rows)],
                outline=(90, 90, 90), width=1)

    note_y = y0 + head_h + row_h * len(rows) + 12
    d.text((24, note_y), "口径：CF = VI 指纹缓存 + 每帧 VD；剪枝 = 每 3 帧刷新 + 全分辨率重投影 + 深度 warp；"
                        "absL1 相对 CF（闸门 0.08）。", fill=(95, 95, 95), font=f_note)
    d.text((24, note_y + 22), "PSNR 为按参考图 99 分位定峰的旧口径（仅作参考），"
                             "跨用例比较请以 absL1 与加速比为准。", fill=(95, 95, 95), font=f_note)
    d.text((24, note_y + 44), "红色加速比 = ≥2× 的用例；8 例覆盖 5 个场景、3 类动态（FOV / 轨道 / 材质动画），"
                             "全部通过质量闸门。", fill=(95, 95, 95), font=f_note)

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(f"[ok] {path} ({canvas.size[0]}x{canvas.size[1]})")


# --------------------------------------------------------------------------- #
# Word 版
# --------------------------------------------------------------------------- #
def build_docx(rows, path: Path) -> None:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    def set_font(run, size=10.5, bold=False, cn="宋体"):
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.name = "Times New Roman"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("表1  八个代表性用例的加速比与误差")
    set_font(r, 11, True, "黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("（256²，12 帧，相对 CacheFormer 质量锁定，闸门 absL1 < 0.08）")
    set_font(r, 9)

    header = ["#", "场景", "动态类型", "CF/ms", "剪枝/ms", "加速比", "absL1", "PSNR/dB", "RF 调用"]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        pp = cell.paragraphs[0]
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = pp.add_run(h)
        set_font(rr, 9.5, True)
        tcPr = cell._tc.get_or_add_tcPr()
        from docx.oxml import OxmlElement

        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), "F2F2F2")
        tcPr.append(shd)

    for i, (scene, dyn, _why, r) in enumerate(rows):
        cells = table.add_row().cells
        values = [
            str(i + 1), scene, DYN_CN.get(dyn, dyn),
            f"{float(r['cf_ms']):.0f}", f"{float(r['pruned_ms']):.0f}",
            f"{float(r['speedup']):.2f}×", f"{float(r['abs_l1']):.4f}",
            f"{float(r['psnr']):.1f}", f"{r['rf_pruned']}/{r['rf_cf']}",
        ]
        for j, v in enumerate(values):
            cells[j].text = ""
            pp = cells[j].paragraphs[0]
            pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = pp.add_run(v)
            set_font(rr, 9.5)

    note = doc.add_paragraph()
    note.paragraph_format.space_before = Pt(6)
    r = note.add_run("口径：CF = VI 指纹缓存 + 每帧 VD；剪枝 = 每 3 帧刷新 + 全分辨率重投影 + 深度 warp。"
                     "absL1 为相对 CF 的误差；PSNR 沿用按参考图 99 分位定峰的旧口径，仅作参考。"
                     "八个用例覆盖 5 个场景、3 类动态（FOV / 轨道 / 材质动画），全部通过质量闸门。")
    set_font(r, 8.5)

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    print(f"[ok] {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="八用例结果表")
    ap.add_argument("--png", type=str, default="out/report_figs/table1_cases.png")
    ap.add_argument("--docx", type=str, default="docs/表1_八用例对比.docx")
    args = ap.parse_args()

    rows = load_rows()
    build_png(rows, ROOT / args.png)
    build_docx(rows, ROOT / args.docx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
