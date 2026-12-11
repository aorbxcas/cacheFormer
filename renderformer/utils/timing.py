# -*- coding: utf-8 -*-
"""计时工具：把「warmup + 中位数/P95 + 显式 cuda sync」固化成接口。

背景（见 docs/指标与计时协议.md）：
  旧脚本把首帧缓冲分配 / kernel 编译算进了均值（实测首跳过帧 1488.9 ms，同类的
  后续帧只有 182.7 ms），导致加速比不可复现。这里统一：
    1. 计时前后 torch.cuda.synchronize()；
    2. 先跑 warmup 帧再统计；
    3. 报告 mean / median / p95，而不只 mean。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional

import torch

__all__ = ["cuda_sync", "PhaseTimer", "PhaseBook", "measure", "format_table"]


def cuda_sync(device: Optional[torch.device] = None) -> None:
    """CUDA 可用且已初始化时同步；CPU 下是空操作。"""
    if torch.cuda.is_available():
        try:
            if device is not None and device.type != "cuda":
                return
            torch.cuda.synchronize(device)
        except Exception:
            # 未初始化 / 驱动异常时不阻塞流程
            pass


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0.0, "mean": float("nan"), "median": float("nan"), "p95": float("nan"),
                "min": float("nan"), "max": float("nan"), "sum": float("nan")}
    t = torch.tensor(values, dtype=torch.float64)
    return {
        "n": float(t.numel()),
        "mean": t.mean().item(),
        "median": t.median().item(),
        "p95": torch.quantile(t, 0.95).item(),
        "min": t.min().item(),
        "max": t.max().item(),
        "sum": t.sum().item(),
    }


class PhaseBook:
    """按阶段累积耗时（毫秒）。"""

    def __init__(self):
        self.records: Dict[str, List[float]] = {}
        self.order: List[str] = []

    def add(self, name: str, ms: float) -> None:
        if name not in self.records:
            self.records[name] = []
            self.order.append(name)
        self.records[name].append(float(ms))

    def merge(self, other: "PhaseBook") -> None:
        for name in other.order:
            for v in other.records[name]:
                self.add(name, v)

    def summary(self) -> Dict[str, Dict[str, float]]:
        return {name: _stats(self.records[name]) for name in self.order}

    def means(self) -> Dict[str, float]:
        return {name: _stats(self.records[name])["mean"] for name in self.order}

    def to_dict(self) -> Dict[str, float]:
        flat: Dict[str, float] = {}
        for name, stat in self.summary().items():
            for k, v in stat.items():
                flat[f"{name}_{k}"] = v
        return flat


class PhaseTimer:
    """上下文管理器：with PhaseTimer("reproject", book): ..."""

    def __init__(self, name: str, book: Optional[PhaseBook] = None,
                 device: Optional[torch.device] = None):
        self.name = name
        self.book = book
        self.device = device
        self.ms: float = 0.0

    def __enter__(self) -> "PhaseTimer":
        cuda_sync(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        cuda_sync(self.device)
        self.ms = (time.perf_counter() - self._t0) * 1000.0
        if self.book is not None:
            self.book.add(self.name, self.ms)
        return False


@contextmanager
def _timed(book: PhaseBook, name: str, device=None):
    with PhaseTimer(name, book, device):
        yield


def measure(
    fn: Callable[[], object],
    repeat: int = 3,
    warmup: int = 2,
    device: Optional[torch.device] = None,
    label: str = "call",
) -> Dict[str, float]:
    """重复调用 fn，返回 {mean, median, p95, min, max, n}（毫秒）。

    先跑 warmup 次（不计入），再跑 repeat 次。每次前后都 sync。
    """
    for _ in range(max(0, int(warmup))):
        fn()
    samples: List[float] = []
    for _ in range(max(1, int(repeat))):
        cuda_sync(device)
        t0 = time.perf_counter()
        fn()
        cuda_sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    out = _stats(samples)
    out["label"] = label  # type: ignore[assignment]
    return out


def format_table(summary: Dict[str, Dict[str, float]], unit: str = "ms") -> str:
    """把 PhaseBook.summary() 打成对齐的文本表。"""
    if not summary:
        return "(empty)"
    header = f"{'phase':<22}{'mean':>10}{'median':>10}{'p95':>10}{'n':>6}"
    lines = [header, "-" * len(header)]
    total_mean = 0.0
    for name, s in summary.items():
        lines.append(f"{name:<22}{s['mean']:>10.1f}{s['median']:>10.1f}{s['p95']:>10.1f}{int(s['n']):>6}")
        total_mean += s["mean"]
    lines.append("-" * len(header))
    lines.append(f"{'TOTAL(mean)':<22}{total_mean:>10.1f}  {unit}")
    return "\n".join(lines)
