#!/usr/bin/env python3
"""Validate completed refresh benchmarks and generate summary tables and figures."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = {"smooth": ("rf", "vi_only", "fixed_r3"),
           "stress": ("rf", "vi_only", "fixed_matched", "adaptive")}
LABELS = {"rf": "Full RenderFormer", "vi_only": "VI cache only",
          "fixed_r3": "VI cache + depth reprojection", "fixed_matched": "Fixed schedule",
          "adaptive": "Adaptive schedule"}
COLORS = {"rf": "#788795", "vi_only": "#507AA3", "fixed_r3": "#187964",
          "fixed_matched": "#507AA3", "adaptive": "#187964"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def aggregate(scene_dir, trajectory, methods):
    config = json.loads((scene_dir / "config.json").read_text(encoding="utf-8"))
    repeats = config["repeats"]
    angles = config["trajectories"][trajectory]
    runs = read_csv(scene_dir / f"{trajectory}_runs.csv")
    frames = read_csv(scene_dir / f"{trajectory}_frames.csv")
    frame_count = len(angles)
    expected_runs = len(methods) * repeats
    if len(runs) != expected_runs or len(frames) != expected_runs * frame_count:
        raise ValueError(f"Incomplete runs in {scene_dir.name}/{trajectory}")

    summaries = []
    for method in methods:
        run_means, times, errors, counts, over_counts = [], [], [], [], []
        for repeat in range(1, repeats + 1):
            run, = [r for r in runs if r["method"] == method and int(r["repeat"]) == repeat]
            seq = [r for r in frames if r["method"] == method and int(r["repeat"]) == repeat]
            if [int(r["frame"]) for r in seq] != list(range(frame_count)) or [
                float(r["angle_deg"]) for r in seq
            ] != angles:
                raise ValueError(f"Invalid frame order or camera angles for {scene_dir.name}/{method}")
            seq_ms = [float(r["ms"]) for r in seq]
            seq_errors = [float(r["absL1_vs_rf"]) for r in seq]
            count = sum(r["refreshed"] == "True" for r in seq)
            hits = sum(r["vi_hit"] == "True" for r in seq)
            over_count = sum(e >= 0.08 for e in seq_errors)
            if (not np.isfinite(seq_ms + seq_errors).all()
                    or min(seq_ms) <= 0 or count != int(run["refresh_n"])
                    or hits != int(run["vi_hits"]) or over_count != int(run["over_008_n"])
                    or not np.allclose(
                        [mean(seq_ms), np.percentile(seq_ms, 95), mean(seq_errors), max(seq_errors)],
                        [float(run[key]) for key in ("mean_ms", "p95_ms", "mean_absL1", "max_absL1")],
                        rtol=2e-6, atol=1e-9,
                    )):
                raise ValueError(f"Summary mismatch for {scene_dir.name}/{method}, repeat {repeat}")
            run_means.append(mean(seq_ms))
            times.extend(seq_ms)
            errors.extend(seq_errors)
            counts.append(count)
            over_counts.append(over_count)
        if len(set(counts)) != 1:
            raise ValueError(f"Refresh count changed between repeats for {scene_dir.name}/{method}")
        summaries.append({"scene": scene_dir.name, "triangles": config["triangles"],
                          "trajectory": trajectory, "method": method, "refresh_n": counts[0],
                          "mean_ms": mean(run_means), "sd_ms": stdev(run_means) if repeats > 1 else 0,
                          "p95_ms": float(np.percentile(times, 95)), "mean_absL1": mean(errors),
                          "max_absL1": max(errors), "over_008_min": min(over_counts),
                          "over_008_max": max(over_counts)})
    if trajectory == "stress" and summaries[-1]["refresh_n"] != summaries[-2]["refresh_n"]:
        raise ValueError(f"Unequal refresh counts for {scene_dir.name}")
    for row in summaries:
        row["speedup_vs_rf"] = summaries[0]["mean_ms"] / row["mean_ms"]
        row["speedup_vs_vi_only"] = summaries[1]["mean_ms"] / row["mean_ms"]
    return summaries


def plot(scenes, summaries, trajectory, destination):
    if trajectory == "smooth":
        methods = METHODS[trajectory]
        panels = [("mean_ms", "Mean latency (ms/frame)"), ("p95_ms", "P95 latency (ms/frame)")]
    else:
        methods = METHODS[trajectory][2:]
        panels = [("max_absL1", "Worst-frame absL1 vs RenderFormer"),
                  ("over_008_max", "Frames with absL1 ≥ 0.08 (of 60)")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    x = np.arange(len(scenes))
    width = 0.76 / len(methods)
    for ax, (field, title) in zip(axes, panels, strict=True):
        for i, method in enumerate(methods):
            rows = [summaries[scene, trajectory, method] for scene in scenes]
            bars = ax.bar(x + (i - (len(methods) - 1) / 2) * width,
                          [row[field] for row in rows], width, color=COLORS[method],
                          label=LABELS[method], yerr=[row["sd_ms"] for row in rows]
                          if field == "mean_ms" else None, capsize=2)
            if field in ("max_absL1", "over_008_max"):
                ax.bar_label(bars, fmt="%.3f" if field == "max_absL1" else "%d", padding=3, fontsize=8)
        if field == "max_absL1":
            ax.axhline(0.08, color="#A13C2B", ls="--", lw=1.0)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xticks(x, scenes)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.24)
        ax.margins(y=0.16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=len(methods), frameon=False)
    fig.savefig(destination, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path("out/ablation_long_sequences"))
    parser.add_argument("--scenes", nargs="+", default=["crystals", "cbox", "tree", "room", "shader-ball"])
    args = parser.parse_args()
    rows = [r for scene in args.scenes for trajectory, methods in METHODS.items()
            for r in aggregate(args.out / scene, trajectory, methods)]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summaries = {(r["scene"], r["trajectory"], r["method"]): r for r in rows}
    plot(args.scenes, summaries, "smooth", args.out / "long_sequence_latency.png")
    plot(args.scenes, summaries, "stress", args.out / "matched_refresh_quality.png")


if __name__ == "__main__":
    main()
