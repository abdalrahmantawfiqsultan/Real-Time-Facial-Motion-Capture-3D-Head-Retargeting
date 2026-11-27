"""Tracking, calibration, retargeting, smoothing, 3D model, and recording control panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from facial_mocap.config import AppConfig


class ControlPanel(QScrollArea):
    """Right-hand dock containing all tracking, smoothing, model, and recording controls."""

    start_clicked = Signal()
    stop_clicked = Signal()
    pause_toggled = Signal(bool)
    recalibrate_clicked = Signal()
    reset_calibration_clicked = Signal()

    retargeting_changed = Signal()
    smoothing_changed = Signal()

    load_model_clicked = Signal()
    inspect_model_clicked = Signal()
    shading_mode_changed = Signal(str)
    reset_camera_clicked = Signal()
    zoom_delta = Signal(float)
    rotate_delta = Signal(float, float)

    record_toggled = Signal(bool, str)  # (recording, label)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWidgetResizable(True)
        self.setMinimumWidth(310)
        self._build_ui()

    def _build_ui(self) -> None:
        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # 1. Tracking Session Controls
        trk_box = QGroupBox("Tracking Controls")
        trk_lay = QVBoxLayout(trk_box)
        r1 = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setStyleSheet("background: #166534; color: white; font-weight: 600; padding: 6px;")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setStyleSheet("background: #991b1b; color: white; font-weight: 600; padding: 6px;")
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        r1.addWidget(self.start_btn)
        r1.addWidget(self.pause_btn)
        r1.addWidget(self.stop_btn)
        trk_lay.addLayout(r1)

        r2 = QHBoxLayout()
        self.calib_btn = QPushButton("Recalibrate Neutral")
        self.reset_calib_btn = QPushButton("Reset Calib")
        r2.addWidget(self.calib_btn)
        r2.addWidget(self.reset_calib_btn)
        trk_lay.addLayout(r2)
        root.addWidget(trk_box)

        # 2. Retargeting Controls
        ret_box = QGroupBox("Retargeting && Head Pose")
        ret_form = QFormLayout(ret_box)
        self.expr_cb = QCheckBox("Enable Facial Expressions")
        self.expr_cb.setChecked(self.config.retargeting.enable_expressions)
        self.rot_cb = QCheckBox("Enable Head Rotation")
        self.rot_cb.setChecked(self.config.retargeting.enable_head_rotation)
        self.mirror_expr_cb = QCheckBox("Mirror Expressions (L/R)")
        self.mirror_expr_cb.setChecked(self.config.retargeting.mirror_expressions)
        ret_form.addRow(self.expr_cb)
        ret_form.addRow(self.rot_cb)
        ret_form.addRow(self.mirror_expr_cb)

        self.expr_sens_spin = QDoubleSpinBox()
        self.expr_sens_spin.setRange(0.1, 2.5)
        self.expr_sens_spin.setSingleStep(0.05)
        self.expr_sens_spin.setValue(self.config.retargeting.expression_sensitivity)

        self.rot_sens_spin = QDoubleSpinBox()
        self.rot_sens_spin.setRange(0.1, 2.5)
        self.rot_sens_spin.setSingleStep(0.05)
        self.rot_sens_spin.setValue(self.config.retargeting.rotation_sensitivity)

        ret_form.addRow("Expr Sensitivity:", self.expr_sens_spin)
        ret_form.addRow("Rot Sensitivity:", self.rot_sens_spin)

        inv_row = QHBoxLayout()
        self.inv_yaw_cb = QCheckBox("Inv Yaw")
        self.inv_yaw_cb.setChecked(self.config.retargeting.invert_yaw)
        self.inv_pitch_cb = QCheckBox("Inv Pitch")
        self.inv_pitch_cb.setChecked(self.config.retargeting.invert_pitch)
        self.inv_roll_cb = QCheckBox("Inv Roll")
        self.inv_roll_cb.setChecked(self.config.retargeting.invert_roll)
        inv_row.addWidget(self.inv_yaw_cb)
        inv_row.addWidget(self.inv_pitch_cb)
        inv_row.addWidget(self.inv_roll_cb)
        ret_form.addRow(inv_row)
        root.addWidget(ret_box)

        # 3. Smoothing Controls
        smt_box = QGroupBox("Motion Smoothing")
        smt_form = QFormLayout(smt_box)
        self.smooth_combo = QComboBox()
        self.smooth_combo.addItem("One Euro Filter (Adaptive)", "one_euro")
        self.smooth_combo.addItem("Exponential Moving Avg (EMA)", "ema")
        self.smooth_combo.addItem("None (Raw Signal)", "none")
        idx = max(0, self.smooth_combo.findData(self.config.smoothing.algorithm))
        self.smooth_combo.setCurrentIndex(idx)
        smt_form.addRow("Algorithm:", self.smooth_combo)

        self.ema_alpha_spin = QDoubleSpinBox()
        self.ema_alpha_spin.setRange(0.05, 1.0)
        self.ema_alpha_spin.setSingleStep(0.05)
        self.ema_alpha_spin.setValue(self.config.smoothing.ema_alpha)

        self.oe_min_cut_spin = QDoubleSpinBox()
        self.oe_min_cut_spin.setRange(0.1, 10.0)
        self.oe_min_cut_spin.setSingleStep(0.1)
        self.oe_min_cut_spin.setValue(self.config.smoothing.one_euro_min_cutoff)

        self.oe_beta_spin = QDoubleSpinBox()
        self.oe_beta_spin.setRange(0.0, 1.0)
        self.oe_beta_spin.setSingleStep(0.01)
        self.oe_beta_spin.setValue(self.config.smoothing.one_euro_beta)

        self.slerp_spin = QDoubleSpinBox()
        self.slerp_spin.setRange(0.05, 1.0)
        self.slerp_spin.setSingleStep(0.05)
        self.slerp_spin.setValue(self.config.smoothing.rotation_slerp_alpha)

        smt_form.addRow("EMA Alpha:", self.ema_alpha_spin)
        smt_form.addRow("1€ Min Cutoff:", self.oe_min_cut_spin)
        smt_form.addRow("1€ Beta:", self.oe_beta_spin)
        smt_form.addRow("SLERP Alpha:", self.slerp_spin)
        root.addWidget(smt_box)

        # 4. 3D Model & Viewport Controls
        mdl_box = QGroupBox("3D Head Model && Viewport")
        mdl_lay = QVBoxLayout(mdl_box)
        m1 = QHBoxLayout()
        self.load_model_btn = QPushButton("Load 3D Model...")
        self.inspect_btn = QPushButton("Model Report")
        m1.addWidget(self.load_model_btn)
        m1.addWidget(self.inspect_btn)
        mdl_lay.addLayout(m1)

        m2 = QHBoxLayout()
        m2.addWidget(QLabel("Shading:"))
        self.shading_combo = QComboBox()
        self.shading_combo.addItem("Studio Skin", "studio_skin")
        self.shading_combo.addItem("Clay", "clay")
        self.shading_combo.addItem("Wireframe", "wireframe")
        m2.addWidget(self.shading_combo)
        mdl_lay.addLayout(m2)

        m3 = QHBoxLayout()
        self.zoom_in_btn = QPushButton("Zoom +")
        self.zoom_out_btn = QPushButton("Zoom -")
        self.rot_left_btn = QPushButton("◀")
        self.rot_right_btn = QPushButton("▶")
        self.reset_cam_btn = QPushButton("Reset View")
        m3.addWidget(self.zoom_in_btn)
        m3.addWidget(self.zoom_out_btn)
        m3.addWidget(self.rot_left_btn)
        m3.addWidget(self.rot_right_btn)
        m3.addWidget(self.reset_cam_btn)
        mdl_lay.addLayout(m3)
        root.addWidget(mdl_box)

        # 5. Dataset / Telemetry Recording
        rec_box = QGroupBox("Session Telemetry Recording")
        rec_lay = QVBoxLayout(rec_box)
        r_row = QHBoxLayout()
        self.label_combo = QComboBox()
        for lbl in [
            "neutral",
            "smiling",
            "blinking",
            "mouth_opening",
            "eyebrow_raising",
            "head_rotation",
            "head_tilting",
            "low_light",
            "custom",
        ]:
            self.label_combo.addItem(lbl)
        self.record_btn = QPushButton("Record CSV")
        self.record_btn.setCheckable(True)
        r_row.addWidget(QLabel("Label:"))
        r_row.addWidget(self.label_combo)
        r_row.addWidget(self.record_btn)
        rec_lay.addLayout(r_row)
        self.record_status_lbl = QLabel("Not recording")
        self.record_status_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        rec_lay.addWidget(self.record_status_lbl)
        root.addWidget(rec_box)

        root.addStretch()
        self.setWidget(container)

        # Connect signals
        self.start_btn.clicked.connect(self.start_clicked)
        self.stop_btn.clicked.connect(self.stop_clicked)
        self.pause_btn.toggled.connect(self.pause_toggled)
        self.calib_btn.clicked.connect(self.recalibrate_clicked)
        self.reset_calib_btn.clicked.connect(self.reset_calibration_clicked)

        for w in (self.expr_cb, self.rot_cb, self.mirror_expr_cb, self.inv_yaw_cb, self.inv_pitch_cb, self.inv_roll_cb):
            w.toggled.connect(self.retargeting_changed)
        self.expr_sens_spin.valueChanged.connect(self.retargeting_changed)
        self.rot_sens_spin.valueChanged.connect(self.retargeting_changed)

        self.smooth_combo.currentIndexChanged.connect(self.smoothing_changed)
        self.ema_alpha_spin.valueChanged.connect(self.smoothing_changed)
        self.oe_min_cut_spin.valueChanged.connect(self.smoothing_changed)
        self.oe_beta_spin.valueChanged.connect(self.smoothing_changed)
        self.slerp_spin.valueChanged.connect(self.smoothing_changed)

        self.load_model_btn.clicked.connect(self.load_model_clicked)
        self.inspect_btn.clicked.connect(self.inspect_model_clicked)
        self.shading_combo.currentIndexChanged.connect(
            lambda: self.shading_mode_changed.emit(str(self.shading_combo.currentData()))
        )
        self.reset_cam_btn.clicked.connect(self.reset_camera_clicked)
        self.zoom_in_btn.clicked.connect(lambda: self.zoom_delta.emit(-0.25))
        self.zoom_out_btn.clicked.connect(lambda: self.zoom_delta.emit(0.25))
        self.rot_left_btn.clicked.connect(lambda: self.rotate_delta.emit(-15.0, 0.0))
        self.rot_right_btn.clicked.connect(lambda: self.rotate_delta.emit(15.0, 0.0))

        self.record_btn.toggled.connect(self._on_record_toggle)

    def _on_record_toggle(self, checked: bool) -> None:
        self.record_btn.setText("Stop Recording" if checked else "Record CSV")
        self.record_toggled.emit(checked, self.label_combo.currentText())
