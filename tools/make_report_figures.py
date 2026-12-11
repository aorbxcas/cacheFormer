#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成"阶段性成果"用的 4 张图（复用 make_figures 里的 Plot，不引入 matplotlib）。

数据全部来自已有产物：
  out/compare_multi_dynamic_vs_cf/rescore/RESCORE.csv   → 三种计时口径 + 35 用例
  out/phase_breakdown_smoke/phase_breakdown.json        → 单帧耗时分解
  out/compare_multi_dynamic_vs_cf/cbox/orbit_only/report.json → 刷新时间线

用法：python tools/make_report_figures.py [--out out/report_figs]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.make_figures import COLORS, Plot  # noqa: E402

SCENE_COLORS = {
    "cbox": COLORS[0],
    "cbox-bunny": COLORS[1],
    "crystals": COLORS[2],
    "shader-ball": COLORS[3],
    "veach-mis": COLORS[4],
}


def fig_speedup_metrics(out: Path) -> None:
    """三种计时口径的均值/中位数对比（论文 3.6 的核心口径修正）。"""
    means = [1.740, 2.055, 1.799]
    medians = [1.626, 1.894, 1.476]
    labels = ["old(full)", "steady mean", "steady model"]
    top = max(means + medians) * 1.3
    p = Plot("Speedup under three timing protocols", "protocol", "speedup (x)",
             (0, 2), (0, top), bar_mode=True)
    p.grouped_bars(labels, {"mean": means, "median": medians})
    p.save(out / "fig1_timing_protocols.png")


def fig_case_speedup(out: Path, rows: List[Dict[str, str]]) -> None:
    """35 个用例的稳态合成加速比（按场景着色），并标出 1x 线。"""
    rows = sorted(rows, key=lambda r: (r["scene"], r["dynamic"]))
    vals = [float(r["speedup_model"]) for r in rows]
    colors = [SCENE_COLORS.get(r["scene"], COLORS[0]) for r in rows]
    top = max(vals) * 1.3
    p = Plot("Per-case speedup (steady, median-composited)", "case (grouped by scene)",
             "speedup (x)", (0, max(1, len(vals) - 1)), (0, top), bar_mode=True)
    p.bars([""] * len(vals), {"speedup": vals}, bar_colors=colors)
    y1 = p.py(1.0)
    p.d.line([(p.px(0), y1), (p.px(len(vals) - 1), y1)], fill=(90, 90, 90), width=2)
    p.d.text((p.px(0) + 6, y1 + 4), "1.0x baseline", fill=(90, 90, 90), font=p.f)
    uses = {r["scene"] for r in rows}
    for name, color in SCENE_COLORS.items():
        if name in uses:
            p.legend.append((name, color))
    p.save(out / "fig2_case_speedup.png")


def fig_phase(out: Path, payload: Dict) -> None:
    rows = payload["rows"][1:] or payload["rows"]
    labels = [f"f{r['frame']}" for r in rows[:8]]
    series = {
        "rf(VI+VD)": [r.get("rf_ms", 0.0) for r in rows[:8]],
        "depth": [r.get("depth_ms", 0.0) for r in rows[:8]],
        "warp/reproject": [r.get("reproject_ms", 0.0) for r in rows[:8]],
        "other": [r.get("other_ms", 0.0) for r in rows[:8]],
    }
    total = max(sum(s[i] for s in series.values()) for i in range(len(labels))) * 1.2
    p = Plot("Per-frame cost breakdown (cbox, refresh every 3)", "frame", "ms",
             (0, max(1, len(labels) - 1)), (0, total), bar_mode=True)
    p.bars(labels, series)
    p.save(out / "fig3_phase_breakdown.png")


def fig_timeline(out: Path, report: Dict, cap: float = 700.0) -> None:
    """逐帧耗时时间线（cbox/orbit_only）。首帧 1488 ms 属 kernel 预热，截断并标注。"""
    frames = report["pruned"]["frames"]
    ms = [f.get("elapsed_ms", 0.0) for f in frames]
    cf = [f.get("elapsed_ms", 0.0) for f in report["cacheformer"]["frames"]]
    n = len(ms)
    idx = list(range(1, n + 1))
    top = cap
    p = Plot("Per-frame latency (cbox / orbit_only)", "frame", "ms",
             (0.5, n + 1.5), (0, top))
    p.line(idx, [min(v, top) for v in ms], COLORS[1], width=3, label="pruned")
    p.line(idx[: len(cf)], cf, COLORS[3], width=2, label="CF (per-frame)")
    for i, f in enumerate(frames):
        if f.get("refreshed"):
            x, y = p.px(i + 1), p.py(min(ms[i], top))
            p.d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=COLORS[0], width=2)
    p.legend.append(("refresh frame", COLORS[0]))
    # 标注被截断的预热帧
    if ms and ms[1] > top:
        x = p.px(2)
        p.d.text((x + 8, p.py(top) + 6), f"f2 = {ms[1]:.0f} ms (warmup, clipped)",
                 fill=(120, 60, 0), font=p.f)
        p.d.line([(x, p.py(top) + 24), (x, p.py(top) + 60)], fill=(120, 60, 0), width=2)
    p.save(out / "fig4_refresh_timeline.png")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成阶段性成果图")
    ap.add_argument("--out", type=str, default="out/report_figs")
    ap.add_argument("--rescore", type=str,
                    default="out/compare_multi_dynamic_vs_cf/rescore/RESCORE.csv")
    ap.add_argument("--phase", type=str, default="out/phase_breakdown_smoke/phase_breakdown.json")
    ap.add_argument("--report", type=str,
                    default="out/compare_multi_dynamic_vs_cf/cbox/orbit_only/report.json")
    args = ap.parse_args()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    fig_speedup_metrics(out)
    rescore = Path(args.rescore)
    if rescore.is_file():
        with open(rescore, "r", encoding="utf-8") as f:
            fig_case_speedup(out, list(csv.DictReader(f)))
    phase = Path(args.phase)
    if phase.is_file():
        fig_phase(out, json.loads(phase.read_text(encoding="utf-8")))
    report = Path(args.report)
    if report.is_file():
        fig_timeline(out, json.loads(report.read_text(encoding="utf-8")))
    print(f"[report-figs] 输出目录 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
