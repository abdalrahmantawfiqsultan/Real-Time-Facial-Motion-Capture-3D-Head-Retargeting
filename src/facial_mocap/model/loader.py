"""Unified 3D head model dispatcher supporting FBX, GLB, glTF, and OBJ."""

from __future__ import annotations

from pathlib import Path

from facial_mocap.model.fbx_loader import load_fbx
from facial_mocap.model.gltf_loader import load_gltf
from facial_mocap.model.obj_loader import load_obj
from facial_mocap.model.structures import ModelAsset

SUPPORTED_EXTENSIONS = {".fbx", ".glb", ".gltf", ".obj"}


class ModelLoader:
    """Loads 3D head models across supported formats into a renderer-agnostic ModelAsset."""

    @staticmethod
    def load(path: str | Path) -> ModelAsset:
        fpath = Path(path)
        ext = fpath.suffix.lower()
        if ext == ".fbx":
            return load_fbx(fpath)
        if ext in (".glb", ".gltf"):
            return load_gltf(fpath)
        if ext == ".obj":
            return load_obj(fpath)
        raise ValueError(
            f"Unsupported 3D model format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )
