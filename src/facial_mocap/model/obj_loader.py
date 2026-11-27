"""Pure-Python Wavefront OBJ (+ optional MTL) loader."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from facial_mocap.model.structures import (
    CompatibilityReport,
    MaterialData,
    MeshData,
    ModelAsset,
    compute_smooth_normals,
    normalize_asset_transforms,
)


def _load_mtl(mtl_path: Path) -> list[MaterialData]:
    if not mtl_path.exists():
        return []
    mats: list[MaterialData] = []
    cur: MaterialData | None = None
    for raw_line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "newmtl" and len(parts) >= 2:
            cur = MaterialData(name=parts[1])
            mats.append(cur)
        elif cur is not None and parts[0] == "Kd" and len(parts) >= 4:
            cur.diffuse_color = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif cur is not None and parts[0] == "Ks" and len(parts) >= 4:
            cur.specular_color = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif cur is not None and parts[0] == "Ns" and len(parts) >= 2:
            cur.shininess = float(parts[1])
    return mats


def load_obj(path: str | Path) -> ModelAsset:
    """Load a static Wavefront OBJ mesh; reports lack of morph targets / facial rigging clearly."""
    t0 = time.perf_counter()
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"OBJ file not found: {fpath}")

    positions: list[list[float]] = []
    uvs_raw: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []
    poly_count = 0
    materials: list[MaterialData] = []

    for raw_line in fpath.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "mtllib" and len(parts) >= 2:
            materials.extend(_load_mtl(fpath.parent / parts[1]))
        elif cmd == "v" and len(parts) >= 4:
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif cmd == "vt" and len(parts) >= 3:
            uvs_raw.append([float(parts[1]), float(parts[2])])
        elif cmd == "f" and len(parts) >= 4:
            poly_count += 1
            face_v: list[int] = []
            for tok in parts[1:]:
                v_idx = int(tok.split("/")[0])
                face_v.append(v_idx - 1 if v_idx > 0 else len(positions) + v_idx)
            for i in range(1, len(face_v) - 1):
                tris.append((face_v[0], face_v[i], face_v[i + 1]))

    if not materials:
        materials.append(MaterialData(name="default_obj"))

    verts = np.asarray(positions, dtype=np.float32) if positions else np.zeros((0, 3), dtype=np.float32)
    idx_arr = np.asarray(tris, dtype=np.uint32) if tris else np.zeros((0, 3), dtype=np.uint32)
    normals = compute_smooth_normals(verts, idx_arr)

    mesh = MeshData(
        name=fpath.stem,
        base_vertices=verts,
        base_normals=normals,
        indices=idx_arr,
        uvs=None,
        material_index=0,
        morph_target_names=[],
        morph_deltas=None,
        raw_polygon_count=poly_count,
    )
    meshes = [mesh] if len(verts) > 0 else []
    center, scale = normalize_asset_transforms(meshes, target_extent=2.0)
    bbox_min = mesh.base_vertices.min(axis=0) if len(verts) > 0 else np.zeros(3)
    bbox_max = mesh.base_vertices.max(axis=0) if len(verts) > 0 else np.zeros(3)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    warnings = [
        "Wavefront OBJ format stores static geometry only (no morph targets and no skeletal rig). "
        "Head rotation is supported, but facial expression animation requires GLB/glTF or FBX with blendshapes/rig."
    ]
    report = CompatibilityReport(
        file_path=str(fpath),
        file_format="obj",
        file_size_bytes=fpath.stat().st_size,
        load_time_ms=elapsed_ms,
        mesh_count=len(meshes),
        total_vertices=len(verts),
        total_polygons=poly_count,
        total_triangles=len(idx_arr),
        materials=materials,
        textures=[],
        bones=[],
        morph_targets_by_mesh={mesh.name: []} if meshes else {},
        unique_morph_targets=[],
        total_morph_channels=0,
        animation_channels=[],
        supports_morph_targets=False,
        supports_facial_rig=False,
        supports_head_rotation=len(meshes) > 0,
        warnings=warnings,
    )
    return ModelAsset(
        source_path=fpath,
        file_format="obj",
        meshes=meshes,
        materials=materials,
        bones=[],
        report=report,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        normalization_scale=scale,
        normalization_center=center,
    )
