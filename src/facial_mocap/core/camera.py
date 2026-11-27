"""Real-time webcam acquisition and thread-safe latest-frame buffer."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time

import cv2
import numpy as np

from facial_mocap.core.types import FramePacket

logger = logging.getLogger(__name__)

# Windows 11 Integrated Webcams work reliably with MSMF/ANY while DSHOW may raise exceptions.
WINDOWS_BACKEND_ORDER = [cv2.CAP_MSMF, cv2.CAP_ANY, cv2.CAP_DSHOW]


@dataclass
class CameraDeviceInfo:
    """Probed camera metadata distinguishing live physical webcams from solid-color virtual drivers."""

    index: int
    is_live: bool
    label: str
    width: int = 0
    height: int = 0
    std_mean: float = 0.0


class LatestFrameBuffer:
    """Single-slot lock-protected buffer that drops outdated frames when consumers lag."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: FramePacket | None = None
        self._dropped_count: int = 0
        self._closed: bool = False

    def put(self, packet: FramePacket) -> None:
        with self._cond:
            if self._latest is not None:
                self._dropped_count += 1
            self._latest = packet
            self._cond.notify_all()

    def get_latest(self, timeout: float = 0.1) -> FramePacket | None:
        with self._cond:
            if self._latest is None and not self._closed:
                self._cond.wait(timeout=timeout)
            pkt = self._latest
            self._latest = None
            return pkt

    def peek_latest(self) -> FramePacket | None:
        with self._lock:
            return self._latest

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    def reset_dropped_count(self) -> None:
        with self._lock:
            self._dropped_count = 0

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._latest = None
            self._cond.notify_all()

    def reopen(self) -> None:
        with self._cond:
            self._closed = False


def probe_cameras(max_index: int = 4) -> list[CameraDeviceInfo]:
    """Probe camera indices 0..max_index-1 and detect live cameras vs static virtual feeds."""
    devices: list[CameraDeviceInfo] = []
    for idx in range(max_index):
        for api in WINDOWS_BACKEND_ORDER[:2]:
            cap = cv2.VideoCapture(idx, api)
            try:
                if not cap.isOpened():
                    continue
                frames: list[np.ndarray] = []
                for _ in range(8):
                    ret, fr = cap.read()
                    if ret and fr is not None and fr.size > 0:
                        frames.append(fr)
                    time.sleep(0.02)
                if frames:
                    last_frame = frames[-1]
                    std_val = float(last_frame.std())
                    temp_diff = (
                        float(np.abs(last_frame.astype(np.float32) - frames[0].astype(np.float32)).mean())
                        if len(frames) >= 2
                        else 0.0
                    )
                    # Static virtual camera placeholders (e.g. disconnected DroidCam) have 0 temporal motion
                    is_live = (std_val > 2.0) and (temp_diff > 0.15)
                    h, w = last_frame.shape[:2]
                    tag = "Live" if is_live else "Virtual/Static"
                    devices.append(
                        CameraDeviceInfo(
                            index=idx,
                            is_live=is_live,
                            label=f"Camera {idx} ({tag})",
                            width=w,
                            height=h,
                            std_mean=std_val,
                        )
                    )
                else:
                    devices.append(
                        CameraDeviceInfo(
                            index=idx,
                            is_live=False,
                            label=f"Camera {idx} (No Signal)",
                        )
                    )
                break
            finally:
                cap.release()
    return devices or [CameraDeviceInfo(index=0, is_live=False, label="Camera 0")]


def select_best_camera_index(preferred_index: int = 0, auto_select_live: bool = True) -> int:
    """Return preferred_index if live (or auto-select disabled), else first live camera index."""
    devices = probe_cameras(max_index=4)
    if not auto_select_live:
        return preferred_index
    for d in devices:
        if d.index == preferred_index and d.is_live:
            return preferred_index
    for d in devices:
        if d.is_live:
            logger.info(
                "Auto-selected live camera index %d (skipping non-live preferred index %d).",
                d.index,
                preferred_index,
            )
            return d.index
    return preferred_index


def enumerate_cameras(max_index: int = 4) -> list[int]:
    """Probe camera indices 0..max_index-1 safely and return available indices."""
    return [d.index for d in probe_cameras(max_index)]


class WebcamCapture:
    """OpenCV webcam wrapper with Windows backend fallback, mirroring, and reconnect recovery."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror
        self._cap: cv2.VideoCapture | None = None
        self._frame_id: int = 0
        self._active_backend: int | None = None
        self._consecutive_failures: int = 0

    def open(self) -> bool:
        """Open the webcam using the first working backend."""
        self.release()
        for api in WINDOWS_BACKEND_ORDER:
            try:
                cap = cv2.VideoCapture(self.device_index, api)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ret, test_frame = cap.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    self._cap = cap
                    self._active_backend = api
                    self._consecutive_failures = 0
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)
                    logger.info(
                        "Webcam %d opened (backend=%s, %dx%d @ %.1f FPS)",
                        self.device_index,
                        api,
                        actual_w,
                        actual_h,
                        actual_fps,
                    )
                    return True
                cap.release()
            except Exception as exc:
                logger.debug("Backend %s failed for camera %d: %s", api, self.device_index, exc)
        logger.error("Failed to open webcam index %d on all backends.", self.device_index)
        return False

    def read_frame(self) -> FramePacket | None:
        """Read one frame with monotonic timestamp, applying horizontal mirroring if enabled."""
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        ts = time.perf_counter()
        if not ret or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= 15:
                logger.warning("Webcam read failed %d times; attempting reconnect.", self._consecutive_failures)
                self.open()
            return None

        self._consecutive_failures = 0
        if self.mirror:
            frame = cv2.flip(frame, 1)

        self._frame_id += 1
        h, w = frame.shape[:2]
        return FramePacket(
            frame_id=self._frame_id,
            capture_ts=ts,
            bgr_frame=frame,
            width=w,
            height=h,
            mirrored=self.mirror,
        )

    def reconfigure(
        self,
        device_index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mirror: bool | None = None,
    ) -> bool:
        """Apply updated camera parameters, reopening the device if needed."""
        reopen_needed = False
        if device_index is not None and device_index != self.device_index:
            self.device_index = device_index
            reopen_needed = True
        if width is not None and width != self.width:
            self.width = width
            reopen_needed = True
        if height is not None and height != self.height:
            self.height = height
            reopen_needed = True
        if fps is not None and fps != self.fps:
            self.fps = fps
            reopen_needed = True
        if mirror is not None:
            self.mirror = mirror

        if reopen_needed or self._cap is None:
            return self.open()
        return True

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
