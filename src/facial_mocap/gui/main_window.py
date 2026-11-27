"""Main PySide6 desktop window unifying webcam preview, 3D OpenGL head viewport, controls, and monitor."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from facial_mocap.config import AppConfig
from facial_mocap.core.pipeline import MocapPipeline
from facial_mocap.core.types import RetargetedPose
from facial_mocap.evaluation.recorder import SessionRecorder
from facial_mocap.gui.control_panel import ControlPanel
from facial_mocap.gui.model_report_dialog import ModelReportDialog
from facial_mocap.gui.performance_panel import PerformancePanel
from facial_mocap.gui.webcam_panel import WebcamPanel
from facial_mocap.logging_utils import get_ring_handler
from facial_mocap.model import ModelAsset, ModelLoader
from facial_mocap.rendering import OpenGLHeadWidget

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main desktop application window for Real-Time Facial Motion Capture & 3D Retargeting."""

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Real-Time Facial Motion Capture & 3D Head Retargeting")
        self.resize(1260, 700)
        self.setMinimumSize(1024, 600)

        self.pipeline = MocapPipeline(config)
        self.recorder = SessionRecorder()
        self._current_asset: ModelAsset | None = None
        self._pipeline_status = "Idle"

        self._build_ui()
        self._connect_signals()
        self._apply_dark_theme()

        # Load default 3D head model
        default_model = config.resolve_path(config.model.default_model_path)
        if default_model.exists():
            self.load_model(default_model, show_popup_warning=False)
        else:
            logger.warning("Default 3D model not found: %s", default_model)

        self._perf_timer = QTimer(self)
        self._perf_timer.timeout.connect(self._update_performance_ui)
        self._perf_timer.start(350)

    def _build_ui(self) -> None:
        central = QWidget()
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # Top split: Webcam (left) | 3D Viewport (center) | Controls (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.webcam_panel = WebcamPanel(self.config.camera)
        splitter.addWidget(self.webcam_panel)

        # Center 3D Viewport wrapper with model compatibility banner
        vp_container = QWidget()
        vp_layout = QVBoxLayout(vp_container)
        vp_layout.setContentsMargins(6, 6, 6, 6)
        vp_layout.setSpacing(6)

        vp_header = QHBoxLayout()
        self.vp_title = QLabel("3D Head Viewport (OpenGL 3.3)")
        self.vp_title.setStyleSheet("font-weight: 600; font-size: 13px; color: #e2e8f0;")
        self.model_info_lbl = QLabel("No model loaded")
        self.model_info_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        vp_header.addWidget(self.vp_title)
        vp_header.addStretch()
        vp_header.addWidget(self.model_info_lbl)
        vp_layout.addLayout(vp_header)

        self.gl_widget = OpenGLHeadWidget(target_fps=self.config.rendering.target_fps)
        self.gl_widget.setMinimumSize(400, 300)
        self.gl_widget.gl_initialized.connect(self._on_gl_initialized)
        self.gl_widget.set_pose_provider(
            self.pipeline.get_latest_pose,
            lambda cap_ts: self.pipeline.monitor.record_render_frame(
                cap_ts, self.pipeline.frame_buffer.dropped_count
            ),
        )
        vp_layout.addWidget(self.gl_widget, stretch=1)

        self.compat_banner = QLabel("")
        self.compat_banner.setWordWrap(True)
        self.compat_banner.setVisible(False)
        self.compat_banner.setStyleSheet(
            "padding: 6px; border-radius: 4px; background: #78350f; color: #fde68a; font-size: 11px;"
        )
        vp_layout.addWidget(self.compat_banner)
        splitter.addWidget(vp_container)

        self.control_panel = ControlPanel(self.config)
        splitter.addWidget(self.control_panel)
        splitter.setSizes([380, 620, 340])

        main_layout.addWidget(splitter, stretch=1)

        self.perf_panel = PerformancePanel()
        main_layout.addWidget(self.perf_panel)

        self.setCentralWidget(central)

    def _connect_signals(self) -> None:
        # Log bridge
        ring = get_ring_handler()
        for existing in list(ring.records):
            self.perf_panel.append_log(existing)
        ring.add_listener(self._on_log_message)

        # Pipeline -> UI
        self.pipeline.preview_ready.connect(self.webcam_panel.update_frame)
        self.pipeline.pose_updated.connect(self._on_pose_updated)
        self.pipeline.error_occurred.connect(self._on_pipeline_error)
        self.pipeline.calibration_completed.connect(self._on_calibration_completed)
        self.pipeline.status_changed.connect(self._on_status_changed)

        # Webcam Panel -> Pipeline
        self.webcam_panel.camera_settings_changed.connect(self.pipeline.reconfigure_camera)
        self.webcam_panel.landmarks_toggled.connect(self.pipeline.set_show_landmarks)
        self.webcam_panel.lighting_toggled.connect(self.pipeline.set_enhance_lighting)

        # Control Panel -> Pipeline / Viewport
        cp = self.control_panel
        cp.start_clicked.connect(self.start_tracking)
        cp.stop_clicked.connect(self.stop_tracking)
        cp.pause_toggled.connect(self._on_pause_toggled)
        cp.recalibrate_clicked.connect(self._on_recalibrate)
        cp.reset_calibration_clicked.connect(self.pipeline.reset_calibration)
        cp.retargeting_changed.connect(self._apply_retargeting_controls)
        cp.smoothing_changed.connect(self._apply_smoothing_controls)

        cp.load_model_clicked.connect(self._prompt_load_model)
        cp.inspect_model_clicked.connect(self._show_model_report)
        cp.shading_mode_changed.connect(self.gl_widget.set_shading_mode)
        cp.reset_camera_clicked.connect(self.gl_widget.reset_camera)
        cp.zoom_delta.connect(self.gl_widget.zoom_by)
        cp.rotate_delta.connect(self.gl_widget.rotate_view)
        cp.record_toggled.connect(self._on_record_toggled)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #111827;
                color: #e5e7eb;
                font-family: "Segoe UI", Arial, sans-serif;
                font-size: 12px;
            }
            QGroupBox {
                border: 1px solid #374151;
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 8px;
                font-weight: 600;
                color: #93c5fd;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QPushButton {
                background-color: #1f2937;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 5px 10px;
            }
            QPushButton:hover {
                background-color: #374151;
            }
            QPushButton:checked {
                background-color: #1d4ed8;
                border-color: #3b82f6;
            }
            QComboBox, QDoubleSpinBox {
                background-color: #1f2937;
                border: 1px solid #374151;
                border-radius: 4px;
                padding: 3px 6px;
            }
            """
        )

    def _on_log_message(self, msg: str) -> None:
        # Invoked safely via Qt event loop if needed; QPlainTextEdit append is guarded by Qt timer/signal
        QTimer.singleShot(0, lambda m=msg: self.perf_panel.append_log(m))

    def start_tracking(self) -> None:
        self.pipeline.start()
        self.control_panel.pause_btn.setChecked(False)

    def stop_tracking(self) -> None:
        self.pipeline.stop()
        if self.recorder.is_recording:
            self.control_panel.record_btn.setChecked(False)

    def _on_pause_toggled(self, paused: bool) -> None:
        self.pipeline.set_paused(paused)
        self.control_panel.pause_btn.setText("Resume" if paused else "Pause")

    def _on_recalibrate(self) -> None:
        if not self.pipeline.is_running:
            QMessageBox.information(self, "Calibration", "Start tracking before calibrating neutral pose.")
            return
        self.pipeline.start_calibration()
        self.statusBar().showMessage("Hold neutral pose facing the camera...", 3000)

    def _on_calibration_completed(self) -> None:
        self.statusBar().showMessage("Neutral calibration captured!", 3000)

    def _on_gl_initialized(self, renderer_name: str) -> None:
        short = renderer_name.split("/")[0].strip()
        self.vp_title.setText(f"3D Head Viewport ({short})")

    def _on_status_changed(self, status: str) -> None:
        self._pipeline_status = status

    def _on_pipeline_error(self, err: str) -> None:
        logger.error("Pipeline error: %s", err)
        self.statusBar().showMessage(f"Error: {err}", 5000)

    def _apply_retargeting_controls(self) -> None:
        cp = self.control_panel
        cfg = self.config.retargeting
        cfg.enable_expressions = cp.expr_cb.isChecked()
        cfg.enable_head_rotation = cp.rot_cb.isChecked()
        cfg.mirror_expressions = cp.mirror_expr_cb.isChecked()
        cfg.expression_sensitivity = cp.expr_sens_spin.value()
        cfg.rotation_sensitivity = cp.rot_sens_spin.value()
        cfg.invert_yaw = cp.inv_yaw_cb.isChecked()
        cfg.invert_pitch = cp.inv_pitch_cb.isChecked()
        cfg.invert_roll = cp.inv_roll_cb.isChecked()

    def _apply_smoothing_controls(self) -> None:
        cp = self.control_panel
        algo = str(cp.smooth_combo.currentData())
        self.pipeline.smoother.configure(
            algorithm=algo,
            ema_alpha=cp.ema_alpha_spin.value(),
            one_euro_min_cutoff=cp.oe_min_cut_spin.value(),
            one_euro_beta=cp.oe_beta_spin.value(),
            rotation_slerp_alpha=cp.slerp_spin.value(),
        )

    def _prompt_load_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 3D Head Model",
            str(self.config.resolve_path("")),
            "3D Models (*.fbx *.glb *.gltf *.obj)",
        )
        if path:
            self.load_model(Path(path), show_popup_warning=True)

    def load_model(self, path: Path, show_popup_warning: bool = True) -> None:
        try:
            asset = ModelLoader.load(path)
        except Exception as exc:
            logger.exception("Failed to load 3D model %s", path)
            QMessageBox.critical(self, "Model Load Error", f"Could not load {path.name}:\n{exc}")
            return

        self._current_asset = asset
        self.gl_widget.load_asset(asset)
        self.pipeline.retargeter.set_available_targets(asset.unique_morph_target_names)

        rep = asset.report
        self.model_info_lbl.setText(
            f"{path.name} | {rep.total_vertices:,} verts | {len(rep.unique_morph_targets)} morphs"
        )
        if not rep.supports_morph_targets and not rep.supports_facial_rig:
            msg = (
                f"Warning: '{path.name}' has no morph targets and no facial rig. "
                "Head rotation works, but facial expressions require morph targets or facial rigging."
            )
            self.compat_banner.setText(msg)
            self.compat_banner.setVisible(True)
            if show_popup_warning:
                QMessageBox.warning(self, "Limited Facial Animation Support", msg)
        else:
            self.compat_banner.setVisible(False)
            for w in rep.warnings:
                logger.info("Model notice (%s): %s", path.name, w)

    def _show_model_report(self) -> None:
        if self._current_asset is None:
            QMessageBox.information(self, "Model Report", "No 3D model is currently loaded.")
            return
        dlg = ModelReportDialog(self._current_asset.report, self)
        dlg.exec()

    def _on_record_toggled(self, active: bool, label: str) -> None:
        if active:
            out_dir = self.recorder.start(
                label=label,
                metadata={
                    "resolution": [self.config.camera.width, self.config.camera.height],
                    "smoothing": self.pipeline.smoother.algorithm,
                    "model": str(self._current_asset.source_path.name) if self._current_asset else None,
                },
            )
            self.control_panel.record_status_lbl.setText(f"Recording '{label}' -> {out_dir.name}")
        else:
            out_dir = self.recorder.stop()
            self.control_panel.record_status_lbl.setText(
                f"Saved {self.recorder.frame_count} frames ({out_dir.name if out_dir else ''})"
            )

    def _on_pose_updated(self, pose: RetargetedPose) -> None:
        if self.recorder.is_recording:
            self.recorder.record_frame(pose, self.pipeline.monitor.snapshot())

    def _update_performance_ui(self) -> None:
        snap = self.pipeline.monitor.snapshot()
        self.perf_panel.update_metrics(snap, self._pipeline_status)

    def closeEvent(self, event) -> None:
        self._perf_timer.stop()
        if self.recorder.is_recording:
            self.recorder.stop()
        self.pipeline.stop()
        get_ring_handler().remove_listener(self._on_log_message)
        self.gl_widget.close()
        super().closeEvent(event)
