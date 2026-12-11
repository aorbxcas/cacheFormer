#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一指标报告器（对应 docs/指标与计时协议.md）。

三种用法：

  1) 自检（不需要模型、不需要数据）：
       python tools/benchmark_metrics.py --selftest

  2) 对已有 case report.json 重新聚合（把「均值」升级成 median/p95，并区分刷新帧/跳过帧）：
       python tools/benchmark_metrics.py --from-report out/compare_multi_dynamic_vs_cf/cbox/orbit_only/report.json

  3) 对两段图像序列做完整指标（absL1 / relL1 / PSNR / SSIM / tLP）：
       python tools/benchmark_metrics.py --pred out/x/pruned --ref out/x/cacheformer --data-range 1.0

  4) GT 参照（先标定，再评分）：
       python tools/benchmark_metrics.py --pred out/x/pruned --gt-root gt_cache/cycles \
           --scene cbox --res 256 --fit-scale

输出：<out>/metrics.json、metrics.csv、metrics.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.utils.metrics import (  # noqa: E402
    MetricAccumulator,
    abs_l1,
    psnr,
    rel_l1,
    ssim,
    summarize,
    temporal_l1,
)
from renderformer.utils import gt_reference as gtr  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".exr", ".hdr", ".npy"}


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _read_image(path: Path) -> torch.Tensor:
    import numpy as np

    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        import imageio.v3 as iio

        arr = iio.imread(path)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return torch.as_tensor(arr[..., :3], dtype=torch.float32)


def _list_images(d: Path) -> List[Path]:
    if not d.is_dir():
        raise SystemExit(f"目录不存在: {d}")
    files = [p for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if not files:
        raise SystemExit(f"目录里没有图像: {d}")
    return files


def _fmt(v: float, nd: int = 4) -> str:
    if v != v:  # nan
        return "nan"
    if v == float("inf"):
        return "inf"
    return f"{v:.{nd}f}"


def _write_outputs(out_dir: Path, payload: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # 扁平 CSV
    flat = payload.get("flat", {})
    if flat:
        with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            for k, v in flat.items():
                w.writerow([k, v])
    (out_dir / "metrics.md").write_text(_render_md(payload), encoding="utf-8")
    print(f"[metrics] 写出 {out_dir/'metrics.json'}")
    print(f"[metrics] 写出 {out_dir/'metrics.csv'}")
    print(f"[metrics] 写出 {out_dir/'metrics.md'}")


def _render_md(payload: dict) -> str:
    lines = [f"# 指标报告：{payload.get('mode', '?')}", ""]
    meta = payload.get("meta", {})
    if meta:
        lines.append("| 项 | 值 |")
        lines.append("|---|---|")
        for k, v in meta.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    for title, table in payload.get("tables", {}).items():
        lines.append(f"## {title}")
        lines.append("")
        lines.append(table)
        lines.append("")
    return "\n".join(lines)


def _stats_table(stats: Dict[str, Dict[str, float]]) -> str:
    header = f"| {'metric':<16} | {'n':>4} | {'mean':>10} | {'median':>10} | {'p95':>10} | {'max':>10} |"
    sep = "|" + "-" * 18 + "|" + "-" * 6 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|" + "-" * 12 + "|"
    rows = [header, sep]
    for name, s in stats.items():
        rows.append(
            f"| {name:<16} | {int(s['n']):>4} | {_fmt(s['mean']):>10} | {_fmt(s['median']):>10} | "
            f"{_fmt(s['p95']):>10} | {_fmt(s['max']):>10} |"
        )
    return "\n".join(rows)


# --------------------------------------------------------------------------- #
# 模式 1：自检
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    torch.manual_seed(0)
    a = torch.rand(2, 3, 32, 32)
    # 1) 完全一致
    assert float(abs_l1(a, a).max()) == 0.0
    p = psnr(a, a, data_range=1.0, peak_mode="std")
    assert torch.isinf(p).all(), "完全相同应给 inf"
    s = ssim(a, a, data_range=1.0)
    assert torch.allclose(s, torch.ones_like(s), atol=1e-4), f"SSIM 自比应为 1，得到 {s}"

    # 2) 已知噪声 → 手算 PSNR 对照
    b = (a + 0.01).clamp(0, 1)
    mse = (a - b).pow(2).mean(dim=(1, 2, 3))
    expect = 10 * torch.log10(1.0 / mse)
    got = psnr(b, a, data_range=1.0, peak_mode="std")
    assert torch.allclose(got, expect, atol=1e-3), f"PSNR 手算不一致 {got} vs {expect}"

    # 3) legacy 口径仍可用（仅对照）
    legacy = psnr(b, a, peak_mode="legacy")
    assert legacy.shape == got.shape

    # 4) 布局自适应：BHWC 与 NCHW 结果一致
    c = a.permute(0, 2, 3, 1).contiguous()
    assert torch.allclose(abs_l1(c, a), abs_l1(a, a))

    # 5) 时序指标
    frames = [torch.zeros(1, 3, 8, 8), torch.ones(1, 3, 8, 8) * 0.1, torch.ones(1, 3, 8, 8) * 0.2]
    t = temporal_l1(frames)
    assert t.shape[0] == 2
    assert abs(float(t[0]) - 0.1) < 1e-5

    # 6) 聚合
    acc = MetricAccumulator()
    acc.add("abs_l1", torch.tensor([0.1, 0.2, 0.3]))
    acc.add("psnr_std", torch.tensor([30.0, 40.0]))
    s1 = acc.summary()
    assert abs(s1["abs_l1"]["median"] - 0.2) < 1e-6
    assert abs(s1["abs_l1"]["mean"] - 0.2) < 1e-6

    # 7) GT 标定：给定已知缩放，应能反解
    gt = torch.rand(16, 16, 3)
    pred = gt / 1000.0
    fit = gtr.fit_scale(pred, gt)
    assert abs(fit["scale"] - 1000.0) < 1.0, f"标定反解失败: {fit}"
    assert fit["r2"] > 0.999

    print("[selftest] metrics/timing/gt_reference 全部通过")
    return 0


# --------------------------------------------------------------------------- #
# 模式 2：从已有 report.json 聚合
# --------------------------------------------------------------------------- #
def _from_report(path: Path, out_dir: Path, skip_first: int = 2) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    per_abs = data.get("per_frame_abs_l1") or []
    per_psnr = data.get("per_frame_psnr") or []
    frames = (data.get("pruned") or {}).get("frames") or []
    cf_frames = (data.get("cacheformer") or {}).get("frames") or []

    refreshed = [bool(f.get("refreshed")) for f in frames] if frames else []
    # 刷新帧与 CF 逐位相同，PSNR 记为 inf/99，需单列，不能混进均值
    abs_all = per_abs
    abs_skip = [v for v, r in zip(per_abs, refreshed) if not r]
    psnr_finite = [v for v in per_psnr if v is not None and v < 98.0]

    acc = MetricAccumulator()
    acc.add("abs_l1_all", torch.tensor(abs_all, dtype=torch.float32))
    if abs_skip:
        acc.add("abs_l1_skip", torch.tensor(abs_skip, dtype=torch.float32))
    if psnr_finite:
        acc.add("psnr_legacy_finite", torch.tensor(psnr_finite, dtype=torch.float32))
    stats = acc.summary()

    cf_ms = [f.get("elapsed_ms") for f in cf_frames if f.get("elapsed_ms")]
    pr_ms = [f.get("elapsed_ms") for f in frames if f.get("elapsed_ms")]
    pr_ref = [f["elapsed_ms"] for f in frames if f.get("elapsed_ms") and f.get("refreshed")]
    pr_skip = [f["elapsed_ms"] for f in frames if f.get("elapsed_ms") and not f.get("refreshed")]
    timing_md = ""
    model_speedup = float("nan")
    if cf_ms and pr_ms:
        s_cf, s_pr = summarize(cf_ms), summarize(pr_ms)
        s_cf2 = summarize(cf_ms[skip_first:])
        s_pr2 = summarize(pr_ms[skip_first:])
        # 稳态：跳过 warmup 后，刷新帧 / 跳过帧分开统计，再按刷新比例合成本模型
        ratio = (len(pr_ref) / len(pr_ms)) if pr_ms else float("nan")
        r_med = summarize(pr_ref)["median"] if pr_ref else float("nan")
        k_med = summarize(pr_skip)["median"] if pr_skip else 0.0
        per_frame = ratio * r_med + (1 - ratio) * k_med if pr_ref and pr_skip else float("nan")
        model_speedup = s_cf2["median"] / per_frame if per_frame else float("nan")

        def row(name, a, b):
            sp = a / b if b else float("nan")
            return f"| {name} | {_fmt(a,1)} | {_fmt(b,1)} | {_fmt(sp,3)}× |"

        timing_md = "\n".join(
            [
                "| 统计口径 | CF ms | pruned ms | 加速比 |",
                "|---|---:|---:|---:|",
                row("全部帧 mean（旧口径，含 warmup）", s_cf["mean"], s_pr["mean"]),
                row(f"去掉前 {skip_first} 帧 mean", s_cf2["mean"], s_pr2["mean"]),
                row(f"去掉前 {skip_first} 帧 median", s_cf2["median"], s_pr2["median"]),
                row(f"去掉前 {skip_first} 帧 p95", s_cf2["p95"], s_pr2["p95"]),
                "",
                "| 成本模型 | 值 |",
                "|---|---:|",
                f"| 刷新帧 median | {_fmt(r_med,1)} ms |",
                f"| 跳过帧 median | {_fmt(k_med,1)} ms |",
                f"| 刷新比例 | {_fmt(ratio*100 if ratio==ratio else float('nan'),1)} % |",
                f"| 合成单帧成本 | {_fmt(per_frame,1)} ms |",
                f"| **模型加速比**（CF median / 单帧成本） | **{_fmt(model_speedup,3)}×** |",
            ]
        )

    reasons: Dict[str, int] = {}
    for f in frames:
        reasons[str(f.get("reason", "?"))] = reasons.get(str(f.get("reason", "?")), 0) + 1
    reason_md = "| reason | 帧数 |\n|---|---:|\n" + "\n".join(
        f"| {k} | {v} |" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])
    )

    payload = {
        "mode": "from-report",
        "meta": {
            "report": str(path),
            "scene": data.get("scene"),
            "dynamic": data.get("dynamic"),
            "frames": len(frames),
            "refresh_ratio": f"{sum(refreshed)}/{len(refreshed)}" if refreshed else "?",
            "note": "刷新帧与 CF 逐位相同，PSNR 记 inf；此处只统计有限值",
        },
        "tables": {
            "误差统计（相对 CF，非真值）": _stats_table(stats),
            "计时（去首帧后）": timing_md,
            "刷新原因分布": reason_md,
        },
        "flat": {
            **{f"absL1_{k}": v for k, v in stats.get("abs_l1_all", {}).items()},
            **({"absL1_skip_median": stats["abs_l1_skip"]["median"]} if "abs_l1_skip" in stats else {}),
            "speedup_all_mean": (data.get("cacheformer", {}).get("mean_ms", 0.0)
                                 / max(1e-6, data.get("pruned", {}).get("mean_ms", 1.0))),
            "speedup_model_steady": model_speedup,
            "skip_first_frames": float(skip_first),
        },
        "stats": stats,
    }
    _write_outputs(out_dir, payload)
    print(_stats_table(stats))
    if timing_md:
        print()
        print(timing_md)
    return 0


# --------------------------------------------------------------------------- #
# 模式 2b：扫描一个结果目录，统一重打分（三种口径并列）
# --------------------------------------------------------------------------- #
def _case_metrics(path: Path, skip_first: int = 2) -> Optional[Dict[str, float]]:
    """从单个 case report.json 抽出重打分所需的全部数字。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    frames = ((data.get("pruned") or {}).get("frames")) or []
    cf = ((data.get("cacheformer") or {}).get("frames")) or []
    cf_ms = [f["elapsed_ms"] for f in cf if f.get("elapsed_ms")]
    pr_ms = [f["elapsed_ms"] for f in frames if f.get("elapsed_ms")]
    if not cf_ms or not pr_ms:
        return None
    ref = [f["elapsed_ms"] for f in frames if f.get("elapsed_ms") and f.get("refreshed")]
    skip = [f["elapsed_ms"] for f in frames if f.get("elapsed_ms") and not f.get("refreshed")]
    ratio = len(ref) / len(pr_ms) if pr_ms else float("nan")
    r_med = summarize(ref)["median"] if ref else float("nan")
    k_med = summarize(skip)["median"] if skip else 0.0
    per_frame = ratio * r_med + (1 - ratio) * k_med if (ref and skip) else float("nan")
    cf_steady = summarize(cf_ms[skip_first:])
    pr_steady = summarize(pr_ms[skip_first:])
    per_abs = data.get("per_frame_abs_l1") or []
    per_psnr = data.get("per_frame_psnr") or []
    refreshed = [bool(f.get("refreshed")) for f in frames]
    abs_skip = [v for v, r in zip(per_abs, refreshed) if not r and v is not None]
    psnr_finite = [v for v in per_psnr if v is not None and v < 98.0]
    return {
        "scene": str(data.get("scene", "?")),
        "dynamic": str(data.get("dynamic", "?")),
        "frames": float(len(pr_ms)),
        "n_refresh": float(len(ref)),
        "cf_mean_old": summarize(cf_ms)["mean"],
        "pr_mean_old": summarize(pr_ms)["mean"],
        "speedup_old": summarize(cf_ms)["mean"] / max(1e-9, summarize(pr_ms)["mean"]),
        "cf_median_steady": cf_steady["median"],
        "pr_median_steady": pr_steady["median"],
        "speedup_steady_mean": cf_steady["mean"] / max(1e-9, pr_steady["mean"]),
        "speedup_steady_median": cf_steady["median"] / max(1e-9, pr_steady["median"]),
        "refresh_ms_median": r_med,
        "skip_ms_median": k_med,
        "refresh_ratio": ratio,
        "per_frame_cost": per_frame,
        "speedup_model": cf_steady["median"] / per_frame if per_frame == per_frame and per_frame else float("nan"),
        "absL1_mean": summarize(per_abs)["mean"] if per_abs else float("nan"),
        "absL1_skip_median": summarize(abs_skip)["median"] if abs_skip else float("nan"),
        "psnr_legacy_median": summarize(psnr_finite)["median"] if psnr_finite else float("nan"),
    }


def _scan_dir(scan_root: Path, out_dir: Path, skip_first: int, include_smoke: bool) -> int:
    reports = sorted(scan_root.glob("**/report.json"))
    if not include_smoke:
        reports = [p for p in reports if "smoke" not in str(p).lower()]
    if not reports:
        raise SystemExit(f"{scan_root} 下没有 report.json")
    rows: List[Dict[str, float]] = []
    for p in reports:
        row = _case_metrics(p, skip_first)
        if row is None:
            continue
        row["_path"] = str(p)  # type: ignore[assignment]
        rows.append(row)
    if not rows:
        raise SystemExit("所有 report.json 都缺少计时字段")

    cols = [
        ("scene", "场景", None, 10),
        ("dynamic", "动态", None, 16),
        ("speedup_old", "旧口径 mean", "×", 6),
        ("speedup_steady_mean", "稳态 mean", "×", 6),
        ("speedup_model", "稳态 median 合成", "×", 6),
        ("absL1_mean", "absL1 均值", "", 4),
        ("absL1_skip_median", "absL1 跳过帧 median", "", 4),
        ("refresh_ms_median", "刷新 ms", "", 1),
        ("skip_ms_median", "跳过 ms", "", 1),
        ("refresh_ratio", "刷新比例", "%", 1),
    ]
    header = "| " + " | ".join(f"{c[1]}" for c in cols) + " |"
    sep = "|" + "|".join("---:" if c[2] is not None else "---" for c in cols) + "|"
    lines = [header, sep]
    for r in rows:
        cells = []
        for key, _label, unit, nd in cols:
            v = r.get(key)
            if unit is None:
                cells.append(str(v))
            elif key == "refresh_ratio":
                cells.append(f"{v*100:.1f}%" if v == v else "nan")
            else:
                cells.append(_fmt(float(v), nd))
        lines.append("| " + " | ".join(cells) + " |")

    def agg(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in rows if r.get(key) == r.get(key)]
        return summarize(vals) if vals else {}

    s_old, s_steady, s_model = agg("speedup_old"), agg("speedup_steady_mean"), agg("speedup_model")
    a_mean = agg("absL1_mean")
    n_pass_old = sum(1 for r in rows if r["speedup_old"] > 1 and r["absL1_mean"] < 0.08)
    n_pass_model = sum(1 for r in rows if r["speedup_model"] > 1 and r["absL1_mean"] < 0.08)
    summary_md = "\n".join(
        [
            "| 汇总 | 加速比 mean | 加速比 median | 加速比 min | 质量通过 |",
            "|---|---:|---:|---:|---:|",
            f"| 旧口径（含 warmup） | {_fmt(s_old.get('mean', float('nan')),3)}× | "
            f"{_fmt(s_old.get('median', float('nan')),3)}× | {_fmt(s_old.get('min', float('nan')),3)}× | {n_pass_old}/{len(rows)} |",
            f"| 稳态 mean | {_fmt(s_steady.get('mean', float('nan')),3)}× | "
            f"{_fmt(s_steady.get('median', float('nan')),3)}× | {_fmt(s_steady.get('min', float('nan')),3)}× | - |",
            f"| **稳态 median 合成** | **{_fmt(s_model.get('mean', float('nan')),3)}×** | "
            f"**{_fmt(s_model.get('median', float('nan')),3)}×** | {_fmt(s_model.get('min', float('nan')),3)}× | {n_pass_model}/{len(rows)} |",
            "",
            f"- absL1 均值（全用例）: {_fmt(a_mean.get('mean', float('nan')))}，max {_fmt(a_mean.get('max', float('nan')))}",
            f"- 用例数: {len(rows)}；warmup 剥离帧数: {skip_first}",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    md = "\n".join(
        [
            "# 统一重打分（三种计时口径并列）",
            "",
            "> 旧口径 = 全部帧 mean（含首帧分配/编译），即现有 SUMMARY.md 的数字；",
            "> 稳态 mean = 剥掉前 N 帧后的逐帧均值；稳态 median 合成 = 按刷新比例把刷新帧/跳过帧的中位耗时合成单帧成本。",
            "",
            summary_md,
            "",
            "## 逐用例",
            "",
            *lines,
        ]
    )
    (out_dir / "RESCORE.md").write_text(md, encoding="utf-8")
    with open(out_dir / "RESCORE.csv", "w", newline="", encoding="utf-8") as f:
        keys = [c[0] for c in cols] + ["frames", "n_refresh", "per_frame_cost", "speedup_steady_median", "psnr_legacy_median"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(md)
    print(f"\n[scan] 写出 {out_dir/'RESCORE.md'} 与 {out_dir/'RESCORE.csv'}")
    return 0


# --------------------------------------------------------------------------- #
# 模式 3/4：图像序列
# --------------------------------------------------------------------------- #
def _from_dirs(
    pred_dir: Path,
    ref_dir: Path,
    data_range: Optional[float],
    out_dir: Path,
    gt_root: Optional[Path],
    scene: Optional[str],
    res: int,
    fit_scale: bool,
    calib_path: Path,
) -> int:
    pred_files = _list_images(pred_dir)
    ref_files = _list_images(ref_dir)
    if len(pred_files) != len(ref_files):
        print(f"[warn] 帧数不同: pred={len(pred_files)} ref={len(ref_files)}，按较短对齐")
    n = min(len(pred_files), len(ref_files))
    if data_range is None:
        data_range = 1.0
        print("[warn] 未给 --data-range，按 LDR 1.0 计算 PSNR/SSIM")

    acc = MetricAccumulator()
    preds, refs = [], []
    for i in range(n):
        p = _read_image(pred_files[i]).unsqueeze(0)
        r = _read_image(ref_files[i]).unsqueeze(0)
        if p.shape != r.shape:
            raise SystemExit(f"形状不一致 @{i}: {tuple(p.shape)} vs {tuple(r.shape)}")
        preds.append(p)
        refs.append(r)
        acc.add("abs_l1", abs_l1(p, r))
        acc.add("rel_l1", rel_l1(p, r))
        acc.add("psnr_std", psnr(p, r, data_range=data_range, peak_mode="std"))
        acc.add("psnr_legacy", psnr(p, r, peak_mode="legacy"))
        pn, rn = (p / data_range).clamp(0, 1), (r / data_range).clamp(0, 1)
        acc.add("ssim", ssim(pn, rn, data_range=1.0))

    stats = acc.summary()
    tables = {"图像指标（相对参照序列）": _stats_table(stats)}

    tl = temporal_l1([x.squeeze(0) for x in preds])
    if tl.numel() > 0:
        tables["时序稳定性（预测序列自身）"] = _stats_table(
            {"tLP": summarize(tl), "tLP_ref": summarize(temporal_l1([x.squeeze(0) for x in refs]))}
        )

    flat = {f"img_{k}_{s}": v for k, st in stats.items() for s, v in st.items()}

    # GT 参照
    if gt_root is not None and scene:
        cal = gtr.load_calibration(calib_path)
        views = gtr.list_gt_views(gt_root, scene, res)
        if not views:
            print(f"[warn] {gt_root}/{scene}/{res} 下没有 GT 视图，跳过 GT 参照")
        else:
            rows = []
            for i in range(min(n, len(views))):
                gt = gtr.load_gt(gt_root, scene, res, views[i])
                if gt is None:
                    continue
                gt_t = torch.as_tensor(gt)
                p = preds[i].squeeze(0)
                if gt_t.shape != p.shape:
                    print(f"[warn] GT 形状 {tuple(gt_t.shape)} 与预测 {tuple(p.shape)} 不一致，跳过")
                    continue
                if fit_scale:
                    info = gtr.fit_scale(p, gt_t)
                    cal.update(scene, info)
                    print(f"[gt] view {views[i]}: scale={info['scale']:.4g} r2={info['r2']:.4f}")
                rows.append(gtr.compare_to_gt(p, gt_t, scale=cal.get(scene)))
            if fit_scale:
                cal.save()
                print(f"[gt] 标定写入 {calib_path}")
            if rows:
                agg = gtr.summarize_gt_series(rows)
                tables["GT 参照（标定后）"] = _stats_table(agg)
                flat.update({f"gt_{k}_{s}": v for k, st in agg.items() for s, v in st.items()})

    payload = {
        "mode": "image-series",
        "meta": {
            "pred": str(pred_dir),
            "ref": str(ref_dir),
            "frames": n,
            "data_range": data_range,
            "gt_scene": scene or "-",
        },
        "tables": tables,
        "flat": flat,
        "stats": stats,
    }
    _write_outputs(out_dir, payload)
    print(_stats_table(stats))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="统一指标报告器")
    ap.add_argument("--selftest", action="store_true", help="合成数据自检")
    ap.add_argument("--from-report", type=str, default=None, help="已有 case report.json")
    ap.add_argument("--skip-first", type=int, default=2,
                    help="稳态统计时跳过的前 N 帧（默认 2，用于剥掉首帧分配/编译开销）")
    ap.add_argument("--pred", type=str, default=None, help="预测图像目录")
    ap.add_argument("--ref", type=str, default=None, help="参照图像目录（CF/RF）")
    ap.add_argument("--data-range", type=float, default=None, help="PSNR/SSIM 动态范围（LDR=1.0）")
    ap.add_argument("--gt-root", type=str, default="gt_cache/cycles")
    ap.add_argument("--scene", type=str, default=None)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--fit-scale", action="store_true", help="重算场景曝光标定并写回")
    ap.add_argument("--scan", type=str, default=None, help="扫描目录下所有 report.json 统一重打分")
    ap.add_argument("--include-smoke", action="store_true", help="--scan 时把 smoke 目录也算进来")
    ap.add_argument("--calibration", type=str, default=str(gtr.DEFAULT_CALIB))
    ap.add_argument("--out", type=str, default=None, help="输出目录")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if args.from_report:
        p = Path(args.from_report)
        out = Path(args.out) if args.out else p.parent / "metrics_v2"
        return _from_report(p, out, args.skip_first)

    if args.scan:
        root = Path(args.scan)
        out = Path(args.out) if args.out else root / "rescore"
        return _scan_dir(root, out, args.skip_first, args.include_smoke)

    if args.pred and args.ref:
        out = Path(args.out) if args.out else Path(args.pred).parent / "metrics_v2"
        return _from_dirs(
            Path(args.pred),
            Path(args.ref),
            args.data_range,
            out,
            Path(args.gt_root) if args.scene else None,
            args.scene,
            args.res,
            args.fit_scale,
            Path(args.calibration),
        )

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
