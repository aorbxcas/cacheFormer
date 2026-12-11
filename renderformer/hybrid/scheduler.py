# -*- coding: utf-8 -*-
"""与前端无关的交互调度内核（对应论文 3.4 / 4.3 的工程部分）。

为什么单独抽出来：
  现在"何时刷新、何时跳过"的逻辑埋在 `PrunedIndirectPipeline._need_refresh` 里，
  依赖 PyTorch 张量与管线状态，编辑器（Blender / Unity）没法直接复用。
  这里把**策略**与**异步执行**解耦：

    TierPolicy       —— 交互档/平衡档/质量档的参数表（纯数据）
    RefreshPolicy    —— 给定场景指纹、相机转角、空洞率，返回 (是否刷新, 原因)
    LatestFrameWorker—— 单工作线程 + 只保留最新请求的队列（新帧覆盖旧帧）

注意：本次**不包含**视口评测代码（按约定 3.9 只写设计文档，见
`docs/集成评测方案_无插件版.md`）。本模块只提供调度内核，可在将来 Blender
桥接层或单元测试里直接调用。
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

__all__ = [
    "TierPolicy",
    "TIERS",
    "tier_policy",
    "RefreshPolicy",
    "LatestFrameWorker",
]


@dataclass(frozen=True)
class TierPolicy:
    """一档交互策略。

    交互档（interactive）：拖拽时只出 Direct，不跑 RF；追求跟手。
    平衡档（balanced）  ：每 N 帧刷新一次间接，中间帧 warp；默认档。
    质量档（quality）   ：松手后补全 RF；转角/空洞门限更宽松，追求收敛质量。
    """

    name: str
    refresh_every: int
    max_camera_rot_deg: float
    max_hole_ratio: float
    direct_only_while_moving: bool
    target_fps: float

    def describe(self) -> str:
        return (
            f"{self.name}: refresh_every={self.refresh_every}, "
            f"rot<{self.max_camera_rot_deg:.0f}°, hole<{self.max_hole_ratio:.2f}, "
            f"direct_only={self.direct_only_while_moving}, target={self.target_fps:.0f}fps"
        )


TIERS: Dict[str, TierPolicy] = {
    "interactive": TierPolicy(
        name="interactive",
        refresh_every=12,
        max_camera_rot_deg=45.0,
        max_hole_ratio=0.5,
        direct_only_while_moving=True,
        target_fps=30.0,
    ),
    "balanced": TierPolicy(
        name="balanced",
        refresh_every=3,
        max_camera_rot_deg=25.0,
        max_hole_ratio=0.35,
        direct_only_while_moving=False,
        target_fps=12.0,
    ),
    "quality": TierPolicy(
        name="quality",
        refresh_every=1,
        max_camera_rot_deg=15.0,
        max_hole_ratio=0.2,
        direct_only_while_moving=False,
        target_fps=5.0,
    ),
}


def tier_policy(name: str) -> TierPolicy:
    if name not in TIERS:
        raise ValueError(f"未知档位 {name}，可选 {sorted(TIERS)}")
    return TIERS[name]


@dataclass
class RefreshPolicy:
    """刷新决策（与 `PrunedIndirectPipeline._need_refresh` 语义一致，但无张量依赖）。

    顺序即优先级：
        force → 首帧/空缓冲 → 场景指纹变化 → 变化后守卫 → 相机转角 → 空洞率 → 定间隔
    """

    tier: TierPolicy = field(default_factory=lambda: TIERS["balanced"])
    guard_frames_after_change: int = 0

    def should_refresh(
        self,
        *,
        scene_key: str,
        last_scene_key: Optional[str],
        has_buffer: bool,
        camera_rot_deg: float,
        frame_idx: int,
        hole_ratio: float = 0.0,
        force: bool = False,
        guard_left: int = 0,
    ) -> Tuple[bool, str]:
        if force:
            return True, "force"
        if not has_buffer or last_scene_key is None:
            return True, "init"
        if scene_key != last_scene_key:
            return True, "scene_change"
        if guard_left > 0:
            return True, "post_change_guard"
        if camera_rot_deg >= self.tier.max_camera_rot_deg:
            return True, "camera_motion"
        if hole_ratio > self.tier.max_hole_ratio:
            return True, "hole_ratio"
        if frame_idx % max(1, self.tier.refresh_every) == 0:
            return True, "interval"
        return False, "skip"


class LatestFrameWorker:
    """单工作线程 + 最新帧优先的异步执行器。

    交互系统的关键约束：慢任务不能排队堆积。这里队列容量为 1，新请求到来时
    丢弃尚未开始的旧请求（`dropped` 计数），保证"总是算最新的那一帧"。

    用法：
        worker = LatestFrameWorker(lambda payload: heavy(payload))
        worker.start()
        worker.submit({"cam": c2w})       # 非阻塞
        if worker.has_result():
            res = worker.take()           # 取最新结果（版本号单调递增）
        worker.stop()
    """

    def __init__(self, fn: Callable[[Any], Any], name: str = "indirect-worker"):
        self.fn = fn
        self.name = name
        self._q: "queue.Queue[Optional[Tuple[int, Any]]]" = queue.Queue(maxsize=1)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._result: Any = None
        self._result_ver = 0
        self._ver = 0
        self.stats = {
            "submitted": 0,
            "completed": 0,
            "dropped": 0,
            "errors": 0,
            "work_ms": 0.0,
            "wait_ms": 0.0,
        }

    # -- lifecycle -------------------------------------------------------- #
    def start(self) -> "LatestFrameWorker":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._loop, name=self.name, daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    # -- api -------------------------------------------------------------- #
    def submit(self, payload: Any) -> bool:
        """提交任务；队列满则丢弃最旧的未开始任务（返回 False 表示这次被丢）。"""
        with self._lock:
            self._ver += 1
            ver = self._ver
        dropped = False
        while True:
            try:
                self._q.put_nowait((ver, payload))
                break
            except queue.Full:
                try:
                    self._q.get_nowait()  # 丢弃最旧
                    dropped = True
                except queue.Empty:
                    pass
        self.stats["submitted"] += 1
        if dropped:
            self.stats["dropped"] += 1
        return not dropped

    def has_result(self) -> bool:
        with self._lock:
            return self._result is not None

    def take(self) -> Any:
        with self._lock:
            res, self._result = self._result, None
            return res

    @property
    def result_version(self) -> int:
        with self._lock:
            return self._result_ver

    @property
    def pending(self) -> bool:
        return bool(self._q.qsize() or self._result is not None)

    # -- worker ----------------------------------------------------------- #
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            ver, payload = item
            t0 = time.perf_counter()
            try:
                out = self.fn(payload)
            except Exception as e:  # noqa: BLE001
                self.stats["errors"] += 1
                print(f"[scheduler] worker 异常: {e}")
                continue
            ms = (time.perf_counter() - t0) * 1000.0
            self.stats["work_ms"] += ms
            self.stats["completed"] += 1
            with self._lock:
                # 只接受更新的版本，避免旧结果覆盖新结果
                if ver >= self._result_ver:
                    self._result = out
                    self._result_ver = ver

    def summary(self) -> Dict[str, float]:
        s = dict(self.stats)
        done = max(1, s["completed"])
        s["work_ms_mean"] = s["work_ms"] / done
        s["drop_rate"] = s["dropped"] / max(1, s["submitted"])
        return s


if __name__ == "__main__":  # pragma: no cover - 手动冒烟
    def _heavy(p):
        time.sleep(0.05)
        return p * 2

    w = LatestFrameWorker(_heavy).start()
    for i in range(5):
        w.submit(i)
        time.sleep(0.01)
    time.sleep(0.2)
    print("result:", w.take(), "version:", w.result_version)
    print("summary:", w.summary())
    pol = RefreshPolicy()
    print(pol.should_refresh(scene_key="a", last_scene_key="a", has_buffer=True,
                             camera_rot_deg=0.0, frame_idx=4))
    print(pol.should_refresh(scene_key="a", last_scene_key="a", has_buffer=True,
                             camera_rot_deg=30.0, frame_idx=5))
    w.stop()
