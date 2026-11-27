"""Neutral pose calibration manager for head rotation and resting expression baselines."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from facial_mocap.core.geometry import (
    normalize_quaternion,
    quaternion_conjugate,
    quaternion_multiply,
)

logger = logging.getLogger(__name__)


@dataclass
class CalibrationState:
    """Stored neutral reference state."""

    is_calibrated: bool = False
    neutral_quaternion: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )
    neutral_blendshapes: dict[str, float] = field(default_factory=dict)


class CalibrationManager:
    """Captures multi-frame averaged neutral head pose and expression baseline."""

    def __init__(self, sample_frames: int = 10) -> None:
        self.sample_frames = max(1, sample_frames)
        self.state = CalibrationState()
        self._collecting = False
        self._quat_samples: list[np.ndarray] = []
        self._bs_samples: list[dict[str, float]] = []

    @property
    def is_collecting(self) -> bool:
        return self._collecting

    def start_calibration(self) -> None:
        """Begin collecting neutral samples from incoming tracked frames."""
        self._collecting = True
        self._quat_samples.clear()
        self._bs_samples.clear()
        logger.info("Calibration started (%d sample frames).", self.sample_frames)

    def set_instant_neutral(
        self,
        quaternion: np.ndarray,
        blendshapes: dict[str, float] | None = None,
    ) -> None:
        """Immediately calibrate using a single tracked frame."""
        self.state.neutral_quaternion = normalize_quaternion(quaternion)
        self.state.neutral_blendshapes = dict(blendshapes or {})
        self.state.is_calibrated = True
        self._collecting = False
        logger.info("Instant neutral calibration applied.")

    def feed(
        self,
        quaternion: np.ndarray,
        blendshapes: dict[str, float],
    ) -> bool:
        """Feed one tracked frame while calibrating. Returns True when calibration completes."""
        if not self._collecting:
            return False

        self._quat_samples.append(normalize_quaternion(quaternion))
        self._bs_samples.append(dict(blendshapes))

        if len(self._quat_samples) < self.sample_frames:
            return False

        # Average quaternions (hemisphere-aligned)
        ref = self._quat_samples[0]
        acc_q = np.zeros(4, dtype=np.float64)
        for q in self._quat_samples:
            acc_q += q if np.dot(q, ref) >= 0.0 else -q
        self.state.neutral_quaternion = normalize_quaternion(acc_q)

        # Average neutral blendshapes (clamp baseline <= 0.35 to avoid eating intentional expressions)
        keys = set().union(*(d.keys() for d in self._bs_samples))
        neutral_bs: dict[str, float] = {}
        for k in keys:
            vals = [d.get(k, 0.0) for d in self._bs_samples]
            neutral_bs[k] = float(np.clip(np.mean(vals), 0.0, 0.35))
        self.state.neutral_blendshapes = neutral_bs
        self.state.is_calibrated = True
        self._collecting = False
        self._quat_samples.clear()
        self._bs_samples.clear()
        logger.info("Neutral calibration completed.")
        return True

    def apply_head_calibration(self, q: np.ndarray) -> np.ndarray:
        """Return head rotation relative to the calibrated neutral orientation."""
        qn = normalize_quaternion(q)
        if not self.state.is_calibrated:
            return qn
        q_inv = quaternion_conjugate(self.state.neutral_quaternion)
        return normalize_quaternion(quaternion_multiply(q_inv, qn))

    def apply_expression_calibration(self, blendshapes: dict[str, float]) -> dict[str, float]:
        """Subtract resting neutral blendshape bias and rescale dynamic range."""
        if not self.state.is_calibrated or not self.state.neutral_blendshapes:
            return dict(blendshapes)
        out: dict[str, float] = {}
        for k, v in blendshapes.items():
            base = self.state.neutral_blendshapes.get(k, 0.0)
            denom = max(0.2, 1.0 - base)
            out[k] = float(np.clip((v - base) / denom, 0.0, 1.0))
        return out

    def reset(self) -> None:
        self._collecting = False
        self._quat_samples.clear()
        self._bs_samples.clear()
        self.state = CalibrationState()
        logger.info("Calibration reset.")
