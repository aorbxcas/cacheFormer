#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 Pillow 画论文图（本环境没有 matplotlib，也不引入新依赖）。

支持 4 类图，全部从已有 JSON/CSV 读数据：
  fig_warp_theta     : absL1 vs 转角（按 warp 模式分线）      ← out/warp_modes/warp_modes.json
  fig_phase_breakdown: 单帧耗时堆叠柱状图                      ← out/phase_breakdown/phase_breakdown.json
  fig_refresh_timeline: 逐帧耗时 + 刷新原因点                  ← out/compare_multi_dynamic_vs_cf/**/report.json
  fig_pareto         : 加速比 vs absL1 散点（消融）            ← out/ablation/ablation.csv

用法：
  python tools/make_figures.py --selftest          # 用合成数据出 4 张图到 out/figures_selftest
  python tools/make_figures.py --all               # 读真实结果，缺文件则跳过
  python tools/make_figures.py --warp_modes out/warp_modes/warp_modes.json --out out/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

W, H = 960, 560
PAD_L, PAD_R, PAD_T, PAD_B = 90, 200, 60, 70
FG = (30, 30, 30)
GRID = (220, 220, 220)
COLORS = [
    (214, 39, 40), (31, 119, 180), (44, 160, 44),
    (255, 127, 14), (148, 103, 189), (140, 86, 75),
]


def _font(size: int = 16):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Plot:
    """极简坐标系：数据坐标 → 画布坐标。"""

    def __init__(self, title: str, xlabel: str, ylabel: str,
                 xlim: Tuple[float, float] = (0, 1), ylim: Tuple[float, float] = (0, 1),
                 logy: bool = False, bar_mode: bool = False):
        self.img = Image.new("RGB", (W, H), "white")
        self.d = ImageDraw.Draw(self.img)
        self.f_t = _font(22)
        self.f = _font(15)
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.xlim, self.ylim, self.logy = xlim, ylim, logy
        self.bar_mode = bar_mode
        self.legend: List[Tuple[str, Tuple[int, int, int]]] = []
        self._draw_frame()

    # 数据 → 像素
    def px(self, x: float) -> float:
        x0, x1 = self.xlim
        t = 0.0 if x1 == x0 else (x - x0) / (x1 - x0)
        return PAD_L + t * (W - PAD_L - PAD_R)

    def py(self, y: float) -> float:
        y0, y1 = self.ylim
        if self.logy:
            y = math.log10(max(y, 1e-12))
            y0, y1 = math.log10(max(y0, 1e-12)), math.log10(max(y1, 1e-12))
        t = 0.0 if y1 == y0 else (y - y0) / (y1 - y0)
        return H - PAD_B - t * (H - PAD_T - PAD_B)

    def _draw_frame(self) -> None:
        d = self.d
        d.text((PAD_L, 18), self.title, fill=FG, font=self.f_t)
        # 网格与刻度
        nx, ny = 5, 5
        for i in range(nx + 1):
            x = self.xlim[0] + (self.xlim[1] - self.xlim[0]) * i / nx
            px = self.px(x)
            d.line([(px, PAD_T), (px, H - PAD_B)], fill=GRID)
            if not self.bar_mode:
                d.text((px - 12, H - PAD_B + 8), f"{x:g}", fill=FG, font=self.f)
        for i in range(ny + 1):
            y = self.ylim[0] + (self.ylim[1] - self.ylim[0]) * i / ny
            py = self.py(y)
            d.line([(PAD_L, py), (W - PAD_R, py)], fill=GRID)
            label = f"{10**y:.3g}" if self.logy else f"{y:.3g}"
            d.text((8, py - 8), label, fill=FG, font=self.f)
        d.rectangle([PAD_L, PAD_T, W - PAD_R, H - PAD_B], outline=FG, width=2)
        d.text((W // 2 - 40, H - 40), self.xlabel, fill=FG, font=self.f)
        d.text((10, 74), self.ylabel, fill=FG, font=self.f)

    def line(self, xs: Sequence[float], ys: Sequence[float], color, width: int = 3,
             label: Optional[str] = None) -> None:
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys) if y == y]
        if len(pts) >= 2:
            self.d.line(pts, fill=color, width=width)
        for p in pts:
            self.d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=color)
        if label:
            self.legend.append((label, color))

    def scatter(self, xs, ys, color, label=None, r=5) -> None:
        for x, y in zip(xs, ys):
            if y != y:
                continue
            p = (self.px(x), self.py(y))
            self.d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color)
        if label:
            self.legend.append((label, color))

    def grouped_bars(self, labels: Sequence[str], series: Dict[str, Sequence[float]],
                     colors: Optional[Sequence[Tuple[int, int, int]]] = None) -> None:
        """并列柱状图（不堆叠）：每个 label 下 k 根柱子。"""
        n = len(labels)
        k = max(1, len(series))
        if n == 0:
            return
        span = (W - PAD_L - PAD_R) / n
        bw = span * 0.8 / k
        for si, (name, vals) in enumerate(series.items()):
            color = (colors or COLORS)[si % len(COLORS)]
            for i, v in enumerate(vals):
                x0 = PAD_L + i * span + span * 0.1 + si * bw
                self.d.rectangle(
                    [x0, self.py(v), x0 + bw * 0.92, self.py(0)],
                    fill=color, outline="white",
                )
            self.legend.append((name, color))
        for i, lab in enumerate(labels):
            self.d.text((PAD_L + i * span + span * 0.2, H - PAD_B + 8), lab, fill=FG, font=self.f)

    def bars(self, labels: Sequence[str], series: Dict[str, Sequence[float]],
             colors: Optional[Sequence[Tuple[int, int, int]]] = None,
             bar_colors: Optional[Sequence[Tuple[int, int, int]]] = None) -> None:
        """堆叠柱状图：series 为 {阶段: 每根柱子的值}。

        bar_colors：逐柱着色（只在单系列时生效），用于"按场景区分用例"这类图。
        """
        n = len(labels)
        if n == 0:
            return
        span = (W - PAD_L - PAD_R) / n
        bottom = [0.0] * n
        single = len(series) == 1
        for si, (name, vals) in enumerate(series.items()):
            color = (colors or COLORS)[si % len(COLORS)]
            for i, v in enumerate(vals):
                x0 = PAD_L + i * span + span * 0.18
                x1 = PAD_L + (i + 1) * span - span * 0.18
                y0 = self.py(bottom[i] + v)
                y1 = self.py(bottom[i])
                c = color
                if single and bar_colors is not None and i < len(bar_colors):
                    c = bar_colors[i]
                self.d.rectangle([x0, y0, x1, y1], fill=c, outline="white")
                bottom[i] += v
            if not single:
                self.legend.append((name, color))
        for i, lab in enumerate(labels):
            if lab:
                self.d.text((PAD_L + i * span + span * 0.3, H - PAD_B + 8), lab, fill=FG, font=self.f)

    def save(self, path: Path) -> None:
        # 图例
        x, y = W - PAD_R + 12, PAD_T + 6
        for name, color in self.legend:
            self.d.rectangle([x, y + 4, x + 16, y + 16], fill=color)
            self.d.text((x + 22, y), name, fill=FG, font=self.f)
            y += 26
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.save(path)
        print(f"[fig] 写出 {path}")

    legend: List = []


# --------------------------------------------------------------------------- #
# 四个绘图函数
# --------------------------------------------------------------------------- #
def fig_warp_theta(payload: Dict, out: Path) -> None:
    rows = payload["rows"]
    modes = sorted({r["mode"] for r in rows})
    angles = sorted({r["angle_deg"] for r in rows})
    ymax = max(0.09, max(r["absL1"] for r in rows) * 1.2)
    p = Plot("absL1 vs camera angle (lower is better)", "camera rotation (deg)",
             "absL1 (vs full RF)", (min(angles), max(angles)), (0.0, ymax))
    for i, m in enumerate(modes):
        ys = []
        for a in angles:
            hit = [r for r in rows if r["mode"] == m and r["angle_deg"] == a]
            ys.append(hit[0]["absL1"] if hit else float("nan"))
        p.line(angles, ys, COLORS[i % len(COLORS)], label=m)
    # 闸门线 0.08
    p.d.line([(p.px(min(angles)), p.py(0.08)), (p.px(max(angles)), p.py(0.08))],
             fill=(120, 120, 120), width=2)
    p.d.text((p.px(min(angles)) + 6, p.py(0.08) + 4), "gate 0.08", fill=(120, 120, 120), font=p.f)
    p.save(out / "fig_warp_theta.png")


def fig_phase_breakdown(payload: Dict, out: Path) -> None:
    rows = payload["rows"][2:] or payload["rows"]
    labels = [f"f{r['frame']}" for r in rows[:8]]
    phases = ["rf_ms", "reproject_ms", "direct_ms", "depth_ms", "other_ms"]
    series = {ph: [r.get(ph, 0.0) for r in rows[:8]] for ph in phases}
    total = max(sum(s[i] for s in series.values()) for i in range(len(labels))) * 1.15
    p = Plot("per-frame cost breakdown", "frame (steady state)", "ms",
             (0, max(1, len(labels) - 1)), (0, total), bar_mode=True)
    p.bars(labels, series)
    p.save(out / "fig_phase_breakdown.png")


def fig_refresh_timeline(report: Dict, out: Path) -> None:
    frames = report["pruned"]["frames"]
    ms = [f.get("elapsed_ms", 0.0) for f in frames]
    idx = list(range(1, len(ms) + 1))
    p = Plot(f"per-frame latency ({report.get('scene')}/{report.get('dynamic')})",
             "frame", "ms", (1, max(2, len(ms))), (0, max(ms) * 1.1))
    p.line(idx, ms, COLORS[1], label="pruned")
    ref = [f.get("elapsed_ms", 0.0) for f in report["cacheformer"]["frames"]]
    p.line(idx[: len(ref)], ref, COLORS[3], width=2, label="cacheformer")
    for i, f in enumerate(frames):
        if f.get("refreshed"):
            x, y = p.px(i + 1), p.py(ms[i])
            p.d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=COLORS[0], width=2)
    p.legend.append(("refresh frame (circle)", COLORS[0]))
    p.save(out / "fig_refresh_timeline.png")


def fig_pareto(rows: List[Dict[str, str]], out: Path) -> None:
    xs = [float(r["absL1_vs_rf_mean"]) for r in rows]
    ys = [float(r["speedup_vs_rf"]) for r in rows]
    xmax = max(xs) * 1.2 if xs else 0.05
    ymax = max(ys) * 1.2 if ys else 3.0
    p = Plot("ablation: speedup vs error", "absL1 (vs full RF)", "speedup",
             (0, max(xmax, 0.02)), (0, max(ymax, 2.0)))
    for i, (x, y) in enumerate(zip(xs, ys)):
        p.scatter([x], [y], COLORS[i % len(COLORS)], r=7)
        p.d.text((p.px(x) + 8, p.py(y) - 8), f"r={rows[i].get('refresh_every','?')}/{rows[i].get('warp_mode','?')}",
                 fill=FG, font=p.f)
    p.save(out / "fig_pareto.png")


# --------------------------------------------------------------------------- #
# 自检（合成数据）
# --------------------------------------------------------------------------- #
def _selftest(out: Path) -> int:
    angles = [0, 10, 20, 30, 40]
    payload = {"rows": [
        {"angle_deg": a, "mode": m, "absL1": base * (1 + a / 15.0), "occ_ratio": 0.1}
        for m, base in (("analytic", 0.01), ("depth", 0.006), ("flow", 0.0065))
        for a in angles
    ]}
    fig_warp_theta(payload, out)

    phase = {"rows": [
        {"frame": i, "total_ms": 240.0, "rf_ms": 200.0 if i % 3 == 0 else 0.0,
         "reproject_ms": 8.0 if i % 3 else 40.0, "direct_ms": 0.0, "depth_ms": 0.0,
         "other_ms": 30.0}
        for i in range(10)
    ]}
    fig_phase_breakdown(phase, out)

    report = {
        "scene": "selftest", "dynamic": "orbit",
        "cacheformer": {"frames": [{"elapsed_ms": 230.0} for _ in range(10)]},
        "pruned": {"frames": [
            {"frame": i + 1, "elapsed_ms": 240.0 if i % 3 == 0 else 6.0, "refreshed": i % 3 == 0}
            for i in range(10)
        ]},
    }
    fig_refresh_timeline(report, out)

    rows = [{"absL1_vs_rf_mean": 0.01, "speedup_vs_rf": 2.2, "refresh_every": 3, "warp_mode": "depth"},
            {"absL1_vs_rf_mean": 0.02, "speedup_vs_rf": 3.1, "refresh_every": 4, "warp_mode": "analytic"}]
    fig_pareto(rows, out)
    print(f"[selftest] 4 张图已写到 {out}")
    return 0


def _load_json(p: Path) -> Optional[Dict]:
    if not p.is_file():
        print(f"[fig] 跳过（缺文件）: {p}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Pillow 画论文图")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--warp_modes", type=str, default="out/warp_modes/warp_modes.json")
    ap.add_argument("--phase", type=str, default="out/phase_breakdown/phase_breakdown.json")
    ap.add_argument("--report", type=str, default="out/compare_multi_dynamic_vs_cf/cbox/orbit_only/report.json")
    ap.add_argument("--ablation", type=str, default="out/ablation/ablation.csv")
    ap.add_argument("--out", type=str, default="out/figures")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if args.selftest:
        return _selftest(ROOT / "out" / "figures_selftest")

    wm = _load_json(Path(args.warp_modes))
    if wm:
        fig_warp_theta(wm, out)
    ph = _load_json(Path(args.phase))
    if ph:
        fig_phase_breakdown(ph, out)
    rp = _load_json(Path(args.report))
    if rp:
        fig_refresh_timeline(rp, out)
    abl = Path(args.ablation)
    if abl.is_file():
        with open(abl, "r", encoding="utf-8") as f:
            fig_pareto(list(csv.DictReader(f)), out)
    else:
        print(f"[fig] 跳过（缺文件）: {abl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
