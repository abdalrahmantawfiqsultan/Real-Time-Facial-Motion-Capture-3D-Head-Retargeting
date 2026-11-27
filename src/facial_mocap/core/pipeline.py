"""Multi-threaded webcam acquisition and MediaPipe tracking pipeline for PySide6."""

from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from facial_mocap.config import AppConfig
from facial_mocap.core.calibration import CalibrationManager
from facial_mocap.core.camera import LatestFrameBuffer, WebcamCapture, select_best_camera_index
from facial_mocap.core.monitor import PerformanceMonitor
from facial_mocap.core.preprocessing import ImagePreprocessor
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.smoothing import MotionSmoother
from facial_mocap.core.tracker import FaceTracker, draw_tracking_overlay
from facial_mocap.core.types import RetargetedPose, TrackingResult

logger = logging.getLogger(__name__)


class CameraWorker(QThread):
    """Dedicated background thread for non-blocking OpenCV webcam acquisition."""

    camera_error = Signal(str)
    camera_ready = Signal(int, int)

    def __init__(
        self,
        capture: WebcamCapture,
        frame_buffer: LatestFrameBuffer,
        monitor: PerformanceMonitor,
    ) -> None:
        super().__init__()
        self.capture = capture
        self.frame_buffer = frame_buffer
        self.monitor = monitor
        self._stop_event = threading.Event()
        self._reconfig_lock = threading.Lock()
        self._pending_reconfig: dict | None = None

    def request_reconfigure(self, **kwargs) -> None:
        with self._reconfig_lock:
            self._pending_reconfig = kwargs

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._stop_event.clear()
        if not self.capture.open():
            self.camera_error.emit(f"Unable to open webcam index {self.capture.device_index}.")
            return
        self.camera_ready.emit(self.capture.width, self.capture.height)

        while not self._stop_event.is_set():
            with self._reconfig_lock:
                reconf = self._pending_reconfig
                self._pending_reconfig = None
            if reconf is not None:
                ok = self.capture.reconfigure(**reconf)
                if ok:
                    self.camera_ready.emit(self.capture.width, self.capture.height)
                else:
                    self.camera_error.emit("Camera reconfiguration failed.")

            pkt = self.capture.read_frame()
            if pkt is None:
                time.sleep(0.005)
                continue
            self.monitor.record_webcam_frame(pkt.capture_ts)
            self.frame_buffer.put(pkt)

        self.capture.release()
        logger.info("CameraWorker stopped cleanly.")


class TrackingWorker(QThread):
    """Dedicated background thread for MediaPipe FaceLandmarker, smoothing, and retargeting."""

    preview_ready = Signal(object, object)  # (np.ndarray BGR vis frame, TrackingResult | None)
    pose_updated = Signal(object)           # RetargetedPose
    tracking_error = Signal(str)
    calibration_completed = Signal()

    def __init__(
        self,
        config: AppConfig,
        frame_buffer: LatestFrameBuffer,
        monitor: PerformanceMonitor,
        retargeter: FacialRetargeter,
    ) -> None:
        super().__init__()
        self.config = config
        self.frame_buffer = frame_buffer
        self.monitor = monitor
        self.retargeter = retargeter
        self.preprocessor = ImagePreprocessor(enhance_lighting=config.camera.enhance_lighting)
        self._stop_event = threading.Event()
        self._paused = False
        self._show_landmarks = True
        self._state_lock = threading.Lock()

    def set_paused(self, paused: bool) -> None:
        with self._state_lock:
            self._paused = paused

    def set_show_landmarks(self, show: bool) -> None:
        with self._state_lock:
            self._show_landmarks = show

    def set_enhance_lighting(self, enabled: bool) -> None:
        with self._state_lock:
            self.preprocessor.enhance_lighting = enabled

    def stop(self) -> None:
        self._stop_event.set()
        self.frame_buffer.close()

    def run(self) -> None:
        self._stop_event.clear()
        model_path = self.config.resolve_path(self.config.tracking.mediapipe_model_path)
        try:
            tracker = FaceTracker(
                model_path=model_path,
                min_face_detection_confidence=self.config.tracking.min_face_detection_confidence,
                min_face_presence_confidence=self.config.tracking.min_face_presence_confidence,
                min_tracking_confidence=self.config.tracking.min_tracking_confidence,
                num_faces=self.config.tracking.num_faces,
            )
        except Exception as exc:
            logger.exception("Failed to initialize FaceTracker")
            self.tracking_error.emit(str(exc))
            return

        try:
            while not self._stop_event.is_set():
                pkt = self.frame_buffer.get_latest(timeout=0.05)
                if pkt is None:
                    continue

                with self._state_lock:
                    paused = self._paused
                    show_lm = self._show_landmarks

                if paused:
                    self.preview_ready.emit(pkt.bgr_frame, None)
                    continue

                rgb = self.preprocessor.process(pkt.bgr_frame)
                result: TrackingResult = tracker.process(
                    rgb_frame=rgb,
                    frame_id=pkt.frame_id,
                    capture_ts=pkt.capture_ts,
                    mirrored=pkt.mirrored,
                )
                self.monitor.record_tracking_frame(result.face_detected, result.tracking_ts)

                was_collecting = self.retargeter.calibration.is_collecting
                pose = self.retargeter.process(result)
                if was_collecting and not self.retargeter.calibration.is_collecting:
                    self.calibration_completed.emit()

                vis_frame = (
                    draw_tracking_overlay(pkt.bgr_frame, result)
                    if show_lm
                    else pkt.bgr_frame
                )
                self.pose_updated.emit(pose)
                self.preview_ready.emit(vis_frame, result)
        finally:
            tracker.close()
            logger.info("TrackingWorker stopped cleanly.")


class MocapPipeline(QObject):
    """High-level coordinator uniting CameraWorker, TrackingWorker, Retargeter, and Monitor."""

    preview_ready = Signal(object, object)
    pose_updated = Signal(object)
    error_occurred = Signal(str)
    calibration_completed = Signal()
    status_changed = Signal(str)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.monitor = PerformanceMonitor()
        self.frame_buffer = LatestFrameBuffer()
        self.smoother = MotionSmoother(
            algorithm=config.smoothing.algorithm,
            ema_alpha=config.smoothing.ema_alpha,
            one_euro_min_cutoff=config.smoothing.one_euro_min_cutoff,
            one_euro_beta=config.smoothing.one_euro_beta,
            one_euro_d_cutoff=config.smoothing.one_euro_d_cutoff,
            rotation_slerp_alpha=config.smoothing.rotation_slerp_alpha,
        )
        self.calibration = CalibrationManager(sample_frames=10)
        self.retargeter = FacialRetargeter(
            config=config.retargeting,
            smoother=self.smoother,
            calibration=self.calibration,
        )
        if config.camera.auto_select_live:
            config.camera.device_index = select_best_camera_index(
                config.camera.device_index, auto_select_live=True
            )
        self.capture = WebcamCapture(
            device_index=config.camera.device_index,
            width=config.camera.width,
            height=config.camera.height,
            fps=config.camera.fps,
            mirror=config.camera.mirror,
        )
        self._pose_lock = threading.Lock()
        self._latest_pose: RetargetedPose | None = None
        self._camera_worker: CameraWorker | None = None
        self._tracking_worker: TrackingWorker | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def get_latest_pose(self) -> RetargetedPose | None:
        with self._pose_lock:
            return self._latest_pose

    def _on_pose_updated(self, pose: RetargetedPose) -> None:
        with self._pose_lock:
            self._latest_pose = pose
        self.pose_updated.emit(pose)

    def start(self) -> None:
        if self._running:
            return
        self.frame_buffer.reopen()
        self.frame_buffer.reset_dropped_count()

        self._camera_worker = CameraWorker(self.capture, self.frame_buffer, self.monitor)
        self._tracking_worker = TrackingWorker(
            self.config, self.frame_buffer, self.monitor, self.retargeter
        )

        self._camera_worker.camera_error.connect(self.error_occurred)
        self._tracking_worker.tracking_error.connect(self.error_occurred)
        self._tracking_worker.preview_ready.connect(self.preview_ready)
        self._tracking_worker.pose_updated.connect(self._on_pose_updated)
        self._tracking_worker.calibration_completed.connect(self.calibration_completed)

        self._tracking_worker.start()
        self._camera_worker.start()
        self._running = True
        self.status_changed.emit("Running")
        logger.info("MocapPipeline started.")

    def stop(self) -> None:
        if not self._running:
            return
        if self._camera_worker is not None:
            self._camera_worker.stop()
        if self._tracking_worker is not None:
            self._tracking_worker.stop()
        if self._camera_worker is not None:
            self._camera_worker.wait(3000)
            self._camera_worker = None
        if self._tracking_worker is not None:
            self._tracking_worker.wait(3000)
            self._tracking_worker = None
        self._running = False
        self.status_changed.emit("Stopped")
        logger.info("MocapPipeline stopped.")

    def set_paused(self, paused: bool) -> None:
        if self._tracking_worker is not None:
            self._tracking_worker.set_paused(paused)
        self.status_changed.emit("Paused" if paused else ("Running" if self._running else "Stopped"))

    def set_show_landmarks(self, show: bool) -> None:
        if self._tracking_worker is not None:
            self._tracking_worker.set_show_landmarks(show)

    def set_enhance_lighting(self, enabled: bool) -> None:
        self.config.camera.enhance_lighting = enabled
        if self._tracking_worker is not None:
            self._tracking_worker.set_enhance_lighting(enabled)

    def reconfigure_camera(
        self,
        device_index: int | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        mirror: bool | None = None,
    ) -> None:
        if device_index is not None:
            self.config.camera.device_index = device_index
        if width is not None:
            self.config.camera.width = width
        if height is not None:
            self.config.camera.height = height
        if fps is not None:
            self.config.camera.fps = fps
        if mirror is not None:
            self.config.camera.mirror = mirror

        if self._camera_worker is not None and self._running:
            self._camera_worker.request_reconfigure(
                device_index=device_index,
                width=width,
                height=height,
                fps=fps,
                mirror=mirror,
            )
        else:
            self.capture.device_index = self.config.camera.device_index
            self.capture.width = self.config.camera.width
            self.capture.height = self.config.camera.height
            self.capture.fps = self.config.camera.fps
            self.capture.mirror = self.config.camera.mirror

    def start_calibration(self) -> None:
        self.calibration.start_calibration()

    def reset_calibration(self) -> None:
        self.calibration.reset()
