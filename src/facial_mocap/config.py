"""Configuration dataclasses and JSON loader for the facial mocap application."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CameraConfig:
    device_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True
    enhance_lighting: bool = False
    auto_select_live: bool = True


@dataclass
class TrackingConfig:
    mediapipe_model_path: str = "assets/models/face_landmarker.task"
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    num_faces: int = 1


@dataclass
class RetargetingConfig:
    blendshape_mapping_path: str = "config/blendshape_mapping.json"
    enable_expressions: bool = True
    enable_head_rotation: bool = True
    mirror_expressions: bool = False
    expression_sensitivity: float = 1.0
    rotation_sensitivity: float = 1.0
    invert_yaw: bool = False
    invert_pitch: bool = False
    invert_roll: bool = False
    yaw_offset_deg: float = 0.0
    pitch_offset_deg: float = 0.0
    roll_offset_deg: float = 0.0
    max_yaw_deg: float = 65.0
    max_pitch_deg: float = 50.0
    max_roll_deg: float = 45.0


@dataclass
class SmoothingConfig:
    algorithm: str = "one_euro"  # "none", "ema", "one_euro"
    ema_alpha: float = 0.35
    one_euro_min_cutoff: float = 1.0
    one_euro_beta: float = 0.8
    one_euro_d_cutoff: float = 1.0
    rotation_slerp_alpha: float = 0.35


@dataclass
class ModelConfig:
    default_model_path: str = "metaHumanHead_52shapekeys_01.fbx"


@dataclass
class RenderingConfig:
    target_fps: int = 60
    shading_mode: str = "studio_skin"  # "studio_skin", "clay", "wireframe"
    wireframe: bool = False


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    retargeting: RetargetingConfig = field(default_factory=RetargetingConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rendering: RenderingConfig = field(default_factory=RenderingConfig)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load application configuration from JSON, falling back to defaults."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "config" / "default_config.json"
    cfg = AppConfig()
    if not cfg_path.exists():
        return cfg

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if "camera" in raw:
        cfg.camera = CameraConfig(**raw["camera"])
    if "tracking" in raw:
        cfg.tracking = TrackingConfig(**raw["tracking"])
    if "retargeting" in raw:
        cfg.retargeting = RetargetingConfig(**raw["retargeting"])
    if "smoothing" in raw:
        cfg.smoothing = SmoothingConfig(**raw["smoothing"])
    if "model" in raw:
        cfg.model = ModelConfig(**raw["model"])
    if "rendering" in raw:
        cfg.rendering = RenderingConfig(**raw["rendering"])
    return cfg


def save_config(cfg: AppConfig, path: str | Path | None = None) -> Path:
    """Persist application configuration to JSON."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "config" / "default_config.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg_path.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    return cfg_path
