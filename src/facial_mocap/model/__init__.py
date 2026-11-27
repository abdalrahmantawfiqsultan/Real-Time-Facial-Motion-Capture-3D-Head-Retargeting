"""3D model loading, inspection, and morph target animation."""

from facial_mocap.model.animator import MorphTargetAnimator
from facial_mocap.model.loader import SUPPORTED_EXTENSIONS, ModelLoader
from facial_mocap.model.structures import (
    BoneInfo,
    CompatibilityReport,
    MaterialData,
    MeshData,
    ModelAsset,
)

__all__ = [
    "BoneInfo",
    "CompatibilityReport",
    "MaterialData",
    "MeshData",
    "ModelAsset",
    "ModelLoader",
    "MorphTargetAnimator",
    "SUPPORTED_EXTENSIONS",
]
