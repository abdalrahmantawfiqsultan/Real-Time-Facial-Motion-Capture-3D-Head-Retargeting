"""Real-time FPS, latency, CPU, RAM, and optional NVIDIA GPU telemetry monitor."""

from __future__ import annotations

import subprocess
import threading
import time
from collections import deque

import psutil

from facial_mocap.core.types import PerformanceSnapshot

try:
    import pynvml

    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    pynvml = None
    _NVML_HANDLE = None


class _RateMeter:
    """Sliding-window event rate calculator."""

    def __init__(self, window_sec: float = 1.5) -> None:
        self.window_sec = window_sec
        self._stamps: deque[float] = deque()

    def tick(self, ts: float | None = None) -> None:
        now = ts if ts is not None else time.perf_counter()
        self._stamps.append(now)
        cutoff = now - self.window_sec
        while self._stamps and self._stamps[0] < cutoff:
            self._stamps.popleft()

    def fps(self) -> float:
        now = time.perf_counter()
        cutoff = now - self.window_sec
        while self._stamps and self._stamps[0] < cutoff:
            self._stamps.popleft()
        if len(self._stamps) < 2:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 1e-6 else 0.0


class PerformanceMonitor:
    """Thread-safe performance monitor for webcam, tracking, rendering, and system resources."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._webcam_rate = _RateMeter()
        self._tracking_rate = _RateMeter()
        self._render_rate = _RateMeter()
        self._latencies_ms: deque[float] = deque(maxlen=60)
        self._face_detected = False
        self._dropped_frames = 0
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)
        self._last_sys_poll = 0.0
        self._cpu_pct = 0.0
        self._ram_mb = 0.0
        self._gpu_pct: float | None = None
        self._last_gpu_poll = 0.0

    def record_webcam_frame(self, ts: float | None = None) -> None:
        with self._lock:
            self._webcam_rate.tick(ts)

    def record_tracking_frame(self, face_detected: bool, ts: float | None = None) -> None:
        with self._lock:
            self._tracking_rate.tick(ts)
            self._face_detected = face_detected

    def record_render_frame(self, capture_ts: float | None = None, dropped_frames: int = 0) -> None:
        now = time.perf_counter()
        with self._lock:
            self._render_rate.tick(now)
            self._dropped_frames = dropped_frames
            if capture_ts and capture_ts > 0.0:
                self._latencies_ms.append(max(0.0, (now - capture_ts) * 1000.0))

    def _poll_gpu_utilization(self) -> float | None:
        if _NVML_HANDLE is not None and pynvml is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
                return float(util.gpu)
            except Exception:
                return None
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=0.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            if out:
                return float(out.splitlines()[0].strip())
        except Exception:
            pass
        return None

    def snapshot(self) -> PerformanceSnapshot:
        now = time.perf_counter()
        if now - self._last_sys_poll >= 0.5:
            self._cpu_pct = psutil.cpu_percent(interval=None)
            self._ram_mb = self._process.memory_info().rss / (1024.0 * 1024.0)
            self._last_sys_poll = now
        if now - self._last_gpu_poll >= 2.5:
            self._gpu_pct = self._poll_gpu_utilization()
            self._last_gpu_poll = now

        with self._lock:
            lat = float(sum(self._latencies_ms) / len(self._latencies_ms)) if self._latencies_ms else 0.0
            return PerformanceSnapshot(
                webcam_fps=self._webcam_rate.fps(),
                tracking_fps=self._tracking_rate.fps(),
                render_fps=self._render_rate.fps(),
                latency_ms=lat,
                cpu_pct=self._cpu_pct,
                gpu_pct=self._gpu_pct,
                ram_mb=self._ram_mb,
                face_detected=self._face_detected,
                dropped_frames=self._dropped_frames,
            )
