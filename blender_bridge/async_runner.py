# -*- coding: utf-8 -*-
"""Blender 端异步执行器：把推理放到后台线程，用 `bpy.app.timers` 回到主线程取结果。

复用 `renderformer.hybrid.scheduler.LatestFrameWorker`（最新帧优先、可丢帧），
这里只补三件事：
  1. 把仓库根目录塞进 `sys.path`，让插件能 import 项目代码；
  2. `register_timer()` / `unregister_timer()`：与 Blender 主循环绑定；
  3. `BlenderBridgeRunner`：请求 → 后台算 → 主线程回调（回填图像/统计）。

注意：Blender 与 PyTorch 同进程会有显存与线程竞争，实际使用建议：
  - `device="cpu"` 做首版联调，或让 RF 单独跑在 GPU 但限制 batch=1；
  - VI 特征放 CPU（仓库 `ViewIndependentCache` 已默认存 CPU）。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

__all__ = ["ensure_repo_on_path", "LatestFrameWorker", "BlenderBridgeRunner", "register_timer"]


def ensure_repo_on_path() -> Optional[str]:
    """把本项目根目录加入 sys.path，返回根目录（失败返回 None）。"""
    try:
        root = Path(__file__).resolve().parents[1]
    except Exception:  # pragma: no cover
        return None
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return s


ensure_repo_on_path()

try:  # pragma: no cover - Blender 外不可用
    from renderformer.hybrid.scheduler import LatestFrameWorker  # type: ignore
except Exception:  # pragma: no cover
    LatestFrameWorker = None  # type: ignore


class _FallbackWorker:
    """没有仓库代码时的最小替代（单线程 + 最新帧覆盖）。"""

    def __init__(self, fn: Callable[[Any], Any]):
        import queue
        import threading

        self.fn = fn
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._result = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.stats = {"submitted": 0, "completed": 0, "dropped": 0, "errors": 0, "work_ms": 0.0}

    def _loop(self):
        import time

        while True:
            payload = self._q.get()
            if payload is None:
                break
            t0 = time.perf_counter()
            try:
                out = self.fn(payload)
            except Exception:
                self.stats["errors"] += 1
                traceback.print_exc()
                continue
            self.stats["work_ms"] += (time.perf_counter() - t0) * 1000.0
            self.stats["completed"] += 1
            with self._lock:
                self._result = out

    def submit(self, payload) -> bool:
        dropped = False
        while True:
            try:
                self._q.put_nowait(payload)
                break
            except Exception:
                try:
                    self._q.get_nowait()
                    dropped = True
                except Exception:
                    pass
        self.stats["submitted"] += 1
        self.stats["dropped"] += int(dropped)
        return not dropped

    def has_result(self) -> bool:
        with self._lock:
            return self._result is not None

    def take(self):
        with self._lock:
            r, self._result = self._result, None
            return r

    def summary(self) -> Dict[str, float]:
        s = dict(self.stats)
        done = max(1, s["completed"])
        s["work_ms_mean"] = s["work_ms"] / done
        s["drop_rate"] = s["dropped"] / max(1, s["submitted"])
        return s


class BlenderBridgeRunner:
    """请求-回调封装：主线程 submit，主线程 poll 取结果并回调。

    用法（插件内）：
        runner = BlenderBridgeRunner(infer_fn, on_result=my_callback)
        runner.request({"camera": c2w, "frame": 12})     # 非阻塞
        runner.poll()                                    # 由 timer 每 50ms 调
    """

    def __init__(
        self,
        infer_fn: Callable[[Any], Any],
        on_result: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ):
        if LatestFrameWorker is not None:
            self.worker = LatestFrameWorker(infer_fn)
        else:
            self.worker = _FallbackWorker(infer_fn)
        self.on_result = on_result
        self.on_error = on_error
        self.last_error: Optional[str] = None

    def request(self, payload: Any) -> bool:
        return bool(self.worker.submit(payload))

    def poll(self) -> bool:
        """返回 True 表示本次取到了新结果。"""
        try:
            if not self.worker.has_result():
                return False
            res = self.worker.take()
        except Exception as e:  # pragma: no cover
            self.last_error = f"{type(e).__name__}: {e}"
            if self.on_error:
                self.on_error(self.last_error)
            return False
        if res is None:
            return False
        if self.on_result:
            self.on_result(res)
        return True

    def stats(self) -> Dict[str, float]:
        try:
            return self.worker.summary()  # type: ignore[attr-defined]
        except Exception:
            return dict(getattr(self.worker, "stats", {}))


# --------------------------------------------------------------------------- #
# Blender timer 绑定
# --------------------------------------------------------------------------- #
_timer_handle: Dict[str, Any] = {}


def register_timer(runner: BlenderBridgeRunner, interval: float = 0.05,
                   name: str = "cacheformer_poll") -> None:
    """注册 bpy timer（每 interval 秒 poll 一次）。"""
    import bpy

    def _tick():
        try:
            runner.poll()
        except Exception:  # pragma: no cover
            traceback.print_exc()
        return interval

    _timer_handle[name] = _tick
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=interval, persistent=True)


def unregister_timer(name: str = "cacheformer_poll") -> None:
    import bpy

    fn = _timer_handle.pop(name, None)
    if fn is not None and bpy.app.timers.is_registered(fn):
        bpy.app.timers.unregister(fn)
