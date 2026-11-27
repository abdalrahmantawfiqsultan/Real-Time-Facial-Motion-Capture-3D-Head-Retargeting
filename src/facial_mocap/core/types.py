"""Core data structures for the facial motion capture pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class FramePacket:
    """Single acquired webcam frame with monotonic capture timestamp."""

    frame_id: int
    capture_ts: float
    bgr_frame: np.ndarray
    width: int
    height: int
    mirrored: bool = True


@dataclass
class LandmarkRegions:
    """3D facial landmarks organized into semantic anatomical regions."""

    left_eye: np.ndarray
    right_eye: np.ndarray
    left_eyebrow: np.ndarray
    right_eyebrow: np.ndarray
    nose: np.ndarray
    outer_mouth: np.ndarray
    inner_mouth: np.ndarray
    jaw: np.ndarray
    face_contour: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "left_eye": self.left_eye,
            "right_eye": self.right_eye,
            "left_eyebrow": self.left_eyebrow,
            "right_eyebrow": self.right_eyebrow,
            "nose": self.nose,
            "outer_mouth": self.outer_mouth,
            "inner_mouth": self.inner_mouth,
            "jaw": self.jaw,
            "face_contour": self.face_contour,
        }


@dataclass
class HeadPose:
    """Estimated 3D head orientation and translation."""

    rotation_matrix: np.ndarray  # (3, 3) float64
    quaternion: np.ndarray  # (4,) xyzw float64
    euler_deg: tuple[float, float, float]  # (yaw, pitch, roll)
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


@dataclass
class TrackingResult:
    """Raw MediaPipe FaceLandmarker inference output for one frame."""

    frame_id: int
    capture_ts: float
    tracking_ts: float
    face_detected: bool
    landmarks_norm: np.ndarray | None = None  # (478, 3)
    regions: LandmarkRegions | None = None
    blendshapes: dict[str, float] = field(default_factory=dict)
    head_pose: HeadPose | None = None
    transform_matrix_4x4: np.ndarray | None = None


@dataclass
class RetargetedPose:
    """Smoothed, calibrated, and retargeted animation pose for the 3D head model."""

    frame_id: int
    capture_ts: float
    processed_ts: float
    face_detected: bool
    morph_weights: dict[str, float] = field(default_factory=dict)
    head_quaternion: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    )
    head_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    raw_blendshapes: dict[str, float] = field(default_factory=dict)
    raw_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class PerformanceSnapshot:
    """Real-time system performance and telemetry metrics."""

    webcam_fps: float = 0.0
    tracking_fps: float = 0.0
    render_fps: float = 0.0
    latency_ms: float = 0.0
    cpu_pct: float = 0.0
    gpu_pct: float | None = None
    ram_mb: float = 0.0
    face_detected: bool = False
    dropped_frames: int = 0
