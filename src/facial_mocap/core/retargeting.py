"""Configurable facial expression and head pose retargeting layer."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from facial_mocap.config import PROJECT_ROOT, RetargetingConfig
from facial_mocap.core.calibration import CalibrationManager
from facial_mocap.core.geometry import (
    apply_rotation_controls,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_euler_deg,
)
from facial_mocap.core.smoothing import MotionSmoother
from facial_mocap.core.types import RetargetedPose, TrackingResult

logger = logging.getLogger(__name__)


@dataclass
class ExpressionRule:
    """Single configurable mapping from a MediaPipe blendshape to a model morph target."""

    source: str
    target: str
    gain: float = 1.0
    min_val: float = 0.0
    max_val: float = 1.0
    deadzone: float = 0.02
    aliases: list[str] = field(default_factory=list)


def _swap_lr_name(name: str) -> str:
    if name.endswith("Left"):
        return name[:-4] + "Right"
    if name.endswith("Right"):
        return name[:-5] + "Left"
    return name


class FacialRetargeter:
    """Converts raw MediaPipe TrackingResults into calibrated, smoothed model animation poses."""

    def __init__(
        self,
        config: RetargetingConfig | None = None,
        smoother: MotionSmoother | None = None,
        calibration: CalibrationManager | None = None,
    ) -> None:
        self.config = config or RetargetingConfig()
        self.smoother = smoother or MotionSmoother()
        self.calibration = calibration or CalibrationManager()
        self.rules: list[ExpressionRule] = []
        self._available_targets: set[str] | None = None
        self._resolved_target_cache: dict[str, str | None] = {}
        self.load_mapping(self.config.blendshape_mapping_path)

    def load_mapping(self, mapping_path: str | Path) -> None:
        p = Path(mapping_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        self.rules.clear()
        self._resolved_target_cache.clear()
        if not p.exists():
            logger.warning("Blendshape mapping file not found: %s; using direct 1:1 fallback.", p)
            return
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("mappings", []):
            self.rules.append(
                ExpressionRule(
                    source=item["source"],
                    target=item.get("target", item["source"]),
                    gain=float(item.get("gain", 1.0)),
                    min_val=float(item.get("min_val", 0.0)),
                    max_val=float(item.get("max_val", 1.0)),
                    deadzone=float(item.get("deadzone", 0.02)),
                    aliases=list(item.get("aliases", [])),
                )
            )
        logger.info("Loaded %d blendshape mapping rules from %s", len(self.rules), p.name)

    def set_available_targets(self, target_names: list[str] | set[str] | None) -> None:
        """Bind target model's morph target names for alias resolution and validation."""
        if target_names is None:
            self._available_targets = None
        else:
            self._available_targets = set(target_names)
        self._resolved_target_cache.clear()

    def _resolve_target_name(self, rule: ExpressionRule) -> str | None:
        if self._available_targets is None:
            return rule.target
        if rule.target in self._resolved_target_cache:
            return self._resolved_target_cache[rule.target]

        candidates = [rule.target, rule.source] + rule.aliases
        lower_map = {t.lower(): t for t in self._available_targets}
        resolved: str | None = None
        for cand in candidates:
            if cand in self._available_targets:
                resolved = cand
                break
            if cand.lower() in lower_map:
                resolved = lower_map[cand.lower()]
                break
        self._resolved_target_cache[rule.target] = resolved
        return resolved

    def map_expressions(self, raw_blendshapes: dict[str, float]) -> dict[str, float]:
        """Map raw MediaPipe blendshapes to model morph target weights using linear interpolation."""
        if not self.config.enable_expressions:
            return {}

        calibrated = self.calibration.apply_expression_calibration(raw_blendshapes)
        mapped: dict[str, float] = {}

        if not self.rules:
            for src, val in calibrated.items():
                tgt = _swap_lr_name(src) if self.config.mirror_expressions else src
                if self._available_targets is None or tgt in self._available_targets:
                    mapped[tgt] = float(
                        np.clip(val * self.config.expression_sensitivity, 0.0, 1.0)
                    )
            return mapped

        for rule in self.rules:
            src_name = _swap_lr_name(rule.source) if self.config.mirror_expressions else rule.source
            raw_val = calibrated.get(src_name, 0.0)
            if raw_val < rule.deadzone:
                val = 0.0
            else:
                # Linear remapping above deadzone with gain & sensitivity
                norm = (raw_val - rule.deadzone) / max(1e-5, 1.0 - rule.deadzone)
                val = norm * rule.gain * self.config.expression_sensitivity
                val = float(np.clip(val, rule.min_val, rule.max_val))

            tgt_name = self._resolve_target_name(rule)
            if tgt_name is not None:
                mapped[tgt_name] = max(mapped.get(tgt_name, 0.0), val)
        return mapped

    def process(self, tracking: TrackingResult) -> RetargetedPose:
        """Transform a TrackingResult into a smoothed, calibrated RetargetedPose."""
        ts = tracking.tracking_ts

        if not tracking.face_detected:
            return RetargetedPose(
                frame_id=tracking.frame_id,
                capture_ts=tracking.capture_ts,
                processed_ts=ts,
                face_detected=False,
            )

        raw_quat = (
            tracking.head_pose.quaternion
            if tracking.head_pose is not None
            else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        )
        raw_euler = tracking.head_pose.euler_deg if tracking.head_pose is not None else (0.0, 0.0, 0.0)

        if self.calibration.is_collecting:
            self.calibration.feed(raw_quat, tracking.blendshapes)

        # Head rotation mapping
        if self.config.enable_head_rotation and tracking.head_pose is not None:
            q_cal = self.calibration.apply_head_calibration(raw_quat)
            euler_cal = rotation_matrix_to_euler_deg(quaternion_to_rotation_matrix(q_cal))
            q_ctrl, euler_ctrl = apply_rotation_controls(
                euler_cal,
                sensitivity=self.config.rotation_sensitivity,
                invert_yaw=self.config.invert_yaw,
                invert_pitch=self.config.invert_pitch,
                invert_roll=self.config.invert_roll,
                yaw_offset_deg=self.config.yaw_offset_deg,
                pitch_offset_deg=self.config.pitch_offset_deg,
                roll_offset_deg=self.config.roll_offset_deg,
                max_yaw_deg=self.config.max_yaw_deg,
                max_pitch_deg=self.config.max_pitch_deg,
                max_roll_deg=self.config.max_roll_deg,
            )
            q_smooth = self.smoother.smooth_quaternion(q_ctrl, ts)
            euler_smooth = rotation_matrix_to_euler_deg(quaternion_to_rotation_matrix(q_smooth))
        else:
            q_smooth = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            euler_smooth = (0.0, 0.0, 0.0)

        # Expression mapping & smoothing
        mapped_weights = self.map_expressions(tracking.blendshapes)
        smoothed_weights = self.smoother.smooth_expressions(mapped_weights, ts)

        import time

        return RetargetedPose(
            frame_id=tracking.frame_id,
            capture_ts=tracking.capture_ts,
            processed_ts=time.perf_counter(),
            face_detected=True,
            morph_weights=smoothed_weights,
            head_quaternion=q_smooth,
            head_euler_deg=euler_smooth,
            raw_blendshapes=dict(tracking.blendshapes),
            raw_euler_deg=raw_euler,
        )
