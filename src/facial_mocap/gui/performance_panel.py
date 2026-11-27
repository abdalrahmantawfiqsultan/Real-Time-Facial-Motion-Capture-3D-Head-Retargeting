"""Real-time FPS, latency, hardware utilization, and event log panel."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from facial_mocap.core.types import PerformanceSnapshot


class PerformancePanel(QWidget):
    """Displays live pipeline FPS, latency, CPU/GPU/RAM telemetry, and log stream."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _make_metric(self, label: str, initial: str = "0.0") -> tuple[QLabel, QLabel]:
        title = QLabel(label)
        title.setStyleSheet("color: #94a3b8; font-size: 11px;")
        val = QLabel(initial)
        val.setStyleSheet("color: #f8fafc; font-size: 13px; font-weight: 600;")
        return title, val

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 4)
        layout.setSpacing(10)

        metrics_box = QGroupBox("Performance Monitor")
        grid = QGridLayout(metrics_box)
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)

        self._labels: dict[str, QLabel] = {}
        specs = [
            ("webcam_fps", "Webcam FPS", "0.0", 0, 0),
            ("tracking_fps", "Tracking FPS", "0.0", 0, 2),
            ("render_fps", "Render FPS", "0.0", 0, 4),
            ("latency_ms", "E2E Latency", "0.0 ms", 0, 6),
            ("cpu_pct", "CPU Usage", "0.0 %", 1, 0),
            ("gpu_pct", "GPU Usage", "N/A", 1, 2),
            ("ram_mb", "RAM Usage", "0 MB", 1, 4),
            ("face_status", "Face Status", "Idle", 1, 6),
        ]
        for key, title_txt, init_txt, r, c in specs:
            t_lbl, v_lbl = self._make_metric(title_txt, init_txt)
            self._labels[key] = v_lbl
            grid.addWidget(t_lbl, r, c)
            grid.addWidget(v_lbl, r, c + 1)

        layout.addWidget(metrics_box, stretch=1)

        log_box = QGroupBox("Event && Error Log")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(6, 4, 6, 4)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(200)
        self.log_view.setFixedHeight(58)
        self.log_view.setStyleSheet("font-family: Consolas, monospace; font-size: 11px; background: #0f172a; color: #cbd5e1;")
        log_layout.addWidget(self.log_view)
        layout.addWidget(log_box, stretch=1)

    def update_metrics(self, snap: PerformanceSnapshot, pipeline_status: str = "Running") -> None:
        self._labels["webcam_fps"].setText(f"{snap.webcam_fps:.1f}")
        self._labels["tracking_fps"].setText(f"{snap.tracking_fps:.1f}")
        self._labels["render_fps"].setText(f"{snap.render_fps:.1f}")
        self._labels["latency_ms"].setText(f"{snap.latency_ms:.1f} ms")
        self._labels["cpu_pct"].setText(f"{snap.cpu_pct:.1f} %")
        self._labels["gpu_pct"].setText(f"{snap.gpu_pct:.0f} %" if snap.gpu_pct is not None else "N/A")
        self._labels["ram_mb"].setText(f"{snap.ram_mb:.0f} MB")
        if pipeline_status != "Running":
            self._labels["face_status"].setText(pipeline_status)
        else:
            self._labels["face_status"].setText("Detected" if snap.face_detected else "Searching...")

    def append_log(self, msg: str) -> None:
        self.log_view.appendPlainText(msg)
