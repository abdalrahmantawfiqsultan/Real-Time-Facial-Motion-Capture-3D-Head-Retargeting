"""PySide6 webcam preview panel with camera configuration and landmark visualization toggles."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from facial_mocap.config import CameraConfig
from facial_mocap.core.camera import probe_cameras
from facial_mocap.core.types import TrackingResult


class WebcamPanel(QWidget):
    """Displays the live webcam feed with landmark overlay and camera settings."""

    camera_settings_changed = Signal(int, int, int, int, bool)  # idx, w, h, fps, mirror
    landmarks_toggled = Signal(bool)
    lighting_toggled = Signal(bool)

    def __init__(self, cam_config: CameraConfig, parent=None) -> None:
        super().__init__(parent)
        self._config = cam_config
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title = QLabel("Webcam Feed & Tracking")
        title.setStyleSheet("font-weight: 600; font-size: 13px; color: #e2e8f0;")
        self.status_badge = QLabel("IDLE")
        self.status_badge.setStyleSheet(
            "padding: 2px 8px; border-radius: 9px; background: #334155; color: #cbd5e1; font-size: 11px; font-weight: 600;"
        )
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.status_badge)
        layout.addLayout(header)

        self.video_label = QLabel("Webcam Preview Inactive\nClick 'Start Tracking' to begin")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(360, 270)
        self.video_label.setFrameShape(QFrame.Shape.StyledPanel)
        self.video_label.setStyleSheet(
            "background-color: #0f172a; color: #94a3b8; border: 1px solid #334155; border-radius: 6px;"
        )
        layout.addWidget(self.video_label, stretch=1)

        # Controls row 1: Camera index, Resolution, FPS
        row1 = QHBoxLayout()
        self.cam_combo = QComboBox()
        for dev in probe_cameras(4):
            self.cam_combo.addItem(dev.label, dev.index)
        cur_cam_idx = max(0, self.cam_combo.findData(self._config.device_index))
        self.cam_combo.setCurrentIndex(cur_cam_idx)

        self.res_combo = QComboBox()
        self.res_combo.addItem("640 x 480", (640, 480))
        self.res_combo.addItem("1280 x 720", (1280, 720))
        res_idx = 1 if (self._config.width, self._config.height) == (1280, 720) else 0
        self.res_combo.setCurrentIndex(res_idx)

        self.fps_combo = QComboBox()
        for fps in (15, 30, 60):
            self.fps_combo.addItem(f"{fps} FPS", fps)
        fps_idx = max(0, self.fps_combo.findData(self._config.fps))
        self.fps_combo.setCurrentIndex(fps_idx)

        row1.addWidget(QLabel("Cam:"))
        row1.addWidget(self.cam_combo)
        row1.addWidget(QLabel("Res:"))
        row1.addWidget(self.res_combo)
        row1.addWidget(QLabel("Rate:"))
        row1.addWidget(self.fps_combo)
        layout.addLayout(row1)

        # Controls row 2: Toggles
        row2 = QHBoxLayout()
        self.mirror_cb = QCheckBox("Mirror")
        self.mirror_cb.setChecked(self._config.mirror)
        self.landmarks_cb = QCheckBox("Landmarks")
        self.landmarks_cb.setChecked(True)
        self.lighting_cb = QCheckBox("CLAHE Light")
        self.lighting_cb.setChecked(self._config.enhance_lighting)
        row2.addWidget(self.mirror_cb)
        row2.addWidget(self.landmarks_cb)
        row2.addWidget(self.lighting_cb)
        row2.addStretch()
        layout.addLayout(row2)

        self.cam_combo.currentIndexChanged.connect(self._emit_camera_change)
        self.res_combo.currentIndexChanged.connect(self._emit_camera_change)
        self.fps_combo.currentIndexChanged.connect(self._emit_camera_change)
        self.mirror_cb.toggled.connect(self._emit_camera_change)
        self.landmarks_cb.toggled.connect(self.landmarks_toggled)
        self.lighting_cb.toggled.connect(self.lighting_toggled)

    def _emit_camera_change(self) -> None:
        idx = int(self.cam_combo.currentData() or 0)
        w, h = self.res_combo.currentData() or (640, 480)
        fps = int(self.fps_combo.currentData() or 30)
        mirror = self.mirror_cb.isChecked()
        self.camera_settings_changed.emit(idx, w, h, fps, mirror)

    def update_frame(self, bgr_frame: np.ndarray, result: TrackingResult | None) -> None:
        if result is None:
            self.status_badge.setText("PAUSED")
            self.status_badge.setStyleSheet(
                "padding: 2px 8px; border-radius: 9px; background: #854d0e; color: #fef08a; font-size: 11px; font-weight: 600;"
            )
        elif result.face_detected:
            self.status_badge.setText("FACE TRACKED")
            self.status_badge.setStyleSheet(
                "padding: 2px 8px; border-radius: 9px; background: #166534; color: #bbf7d0; font-size: 11px; font-weight: 600;"
            )
        else:
            self.status_badge.setText("NO FACE")
            self.status_badge.setStyleSheet(
                "padding: 2px 8px; border-radius: 9px; background: #991b1b; color: #fecaca; font-size: 11px; font-weight: 600;"
            )

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(pix)
