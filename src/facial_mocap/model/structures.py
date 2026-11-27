"""Renderer-agnostic 3D model data structures and compatibility inspection report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass
class MaterialData:
    """Surface material properties extracted from a 3D asset."""

    name: str
    diffuse_color: tuple[float, float, float] = (0.76, 0.62, 0.54)
    specular_color: tuple[float, float, float] = (0.4, 0.4, 0.4)
    shininess: float = 24.0
    texture_path: str | None = None
    texture_found: bool = False


@dataclass
class BoneInfo:
    """Skeleton joint / bone metadata for rigged models."""

    name: str
    parent_name: str | None = None
    is_facial_bone: bool = False


@dataclass
class MeshData:
    """Single triangulated mesh with optional dense float32 morph-target delta matrix."""

    name: str
    base_vertices: np.ndarray        # (N, 3) float32
    base_normals: np.ndarray         # (N, 3) float32
    indices: np.ndarray              # (M, 3) uint32 triangle vertex indices
    uvs: np.ndarray | None = None    # (N, 2) float32 or None
    material_index: int = 0
    morph_target_names: list[str] = field(default_factory=list)
    # Dense matrix of shape (K, N*3) float32 representing full displacement at weight=1.0
    morph_deltas: np.ndarray | None = None
    raw_polygon_count: int = 0

    @property
    def vertex_count(self) -> int:
        return int(self.base_vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def morph_count(self) -> int:
        return len(self.morph_target_names)


@dataclass
class CompatibilityReport:
    """Detailed inspection report produced whenever a 3D head model is loaded."""

    file_path: str
    file_format: str
    file_size_bytes: int
    load_time_ms: float
    mesh_count: int
    total_vertices: int
    total_polygons: int
    total_triangles: int
    materials: list[MaterialData] = field(default_factory=list)
    textures: list[dict[str, str | bool]] = field(default_factory=list)
    bones: list[BoneInfo] = field(default_factory=list)
    morph_targets_by_mesh: dict[str, list[str]] = field(default_factory=dict)
    unique_morph_targets: list[str] = field(default_factory=list)
    total_morph_channels: int = 0
    animation_channels: list[str] = field(default_factory=list)
    supports_morph_targets: bool = False
    supports_facial_rig: bool = False
    supports_head_rotation: bool = True
    warnings: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [
            f"Model Compatibility Report: {Path(self.file_path).name}",
            f"  Format:            {self.file_format.upper()} ({self.file_size_bytes:,} bytes)",
            f"  Load Time:         {self.load_time_ms:.1f} ms",
            f"  Meshes:            {self.mesh_count}",
            f"  Total Vertices:    {self.total_vertices:,}",
            f"  Total Polygons:    {self.total_polygons:,} (Triangulated: {self.total_triangles:,})",
            f"  Materials:         {len(self.materials)}",
            f"  Textures:          {len(self.textures)}",
            f"  Skeleton Bones:    {len(self.bones)}",
            f"  Morph Channels:    {self.total_morph_channels} ({len(self.unique_morph_targets)} unique)",
            f"  Animation Curves:  {len(self.animation_channels)}",
            f"  Morph Animation:   {'SUPPORTED' if self.supports_morph_targets else 'NOT SUPPORTED'}",
            f"  Facial Bone Rig:   {'SUPPORTED' if self.supports_facial_rig else 'NOT PRESENT'}",
            f"  Head Rotation:     {'SUPPORTED' if self.supports_head_rotation else 'NOT SUPPORTED'}",
        ]
        if self.morph_targets_by_mesh:
            lines.append("  Mesh Breakdown:")
            for mname, tnames in self.morph_targets_by_mesh.items():
                lines.append(f"    - {mname}: {len(tnames)} morph targets")
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    [!] {w}")
        return "\n".join(lines)


@dataclass
class ModelAsset:
    """Renderer-agnostic 3D head asset ready for morph animation and rendering."""

    source_path: Path
    file_format: str
    meshes: list[MeshData]
    materials: list[MaterialData]
    bones: list[BoneInfo]
    report: CompatibilityReport
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    normalization_scale: float = 1.0
    normalization_center: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float32)
    )

    @property
    def unique_morph_target_names(self) -> list[str]:
        return list(self.report.unique_morph_targets)


def compute_smooth_normals(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals via vectorized NumPy scatter-add."""
    v = np.asarray(vertices, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.int64)
    normals = np.zeros_like(v, dtype=np.float32)
    if len(idx) == 0 or len(v) == 0:
        return normals

    v0 = v[idx[:, 0]]
    v1 = v[idx[:, 1]]
    v2 = v[idx[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    np.add.at(normals, idx[:, 0], face_normals)
    np.add.at(normals, idx[:, 1], face_normals)
    np.add.at(normals, idx[:, 2], face_normals)

    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = norms > 1e-8
    normals[safe[:, 0]] /= norms[safe[:, 0]]
    normals[~safe[:, 0]] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return normals


def normalize_asset_transforms(meshes: list[MeshData], target_extent: float = 2.0) -> tuple[np.ndarray, float]:
    """Center all meshes at origin and scale uniformly so max bounding-box extent equals target_extent."""
    if not meshes:
        return np.zeros(3, dtype=np.float32), 1.0

    all_min = np.min([m.base_vertices.min(axis=0) for m in meshes], axis=0)
    all_max = np.max([m.base_vertices.max(axis=0) for m in meshes], axis=0)
    center = ((all_min + all_max) * 0.5).astype(np.float32)
    extent = float(np.max(all_max - all_min))
    scale = target_extent / extent if extent > 1e-6 else 1.0

    for mesh in meshes:
        mesh.base_vertices = ((mesh.base_vertices - center) * scale).astype(np.float32)
        if mesh.morph_deltas is not None and mesh.morph_deltas.size > 0:
            mesh.morph_deltas = (mesh.morph_deltas * scale).astype(np.float32)
        mesh.base_normals = compute_smooth_normals(mesh.base_vertices, mesh.indices)

    return center, scale
