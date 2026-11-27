"""Pure-Python glTF 2.0 (.gltf) and binary GLB (.glb) model loader with morph targets and skin inspection."""

from __future__ import annotations

import base64
import json
import logging
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from facial_mocap.model.structures import (
    BoneInfo,
    CompatibilityReport,
    MaterialData,
    MeshData,
    ModelAsset,
    compute_smooth_normals,
    normalize_asset_transforms,
)

logger = logging.getLogger(__name__)

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _read_accessor(gltf: dict[str, Any], buffers: list[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    buf = buffers[bv.get("buffer", 0)]
    comp_dt = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    n_comp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = bv.get("byteStride")

    if stride is None or stride == comp_dt.itemsize * n_comp:
        arr = np.frombuffer(buf, dtype=comp_dt, count=count * n_comp, offset=offset).copy()
        if n_comp > 1:
            arr = arr.reshape(count, n_comp)
    else:
        item_bytes = comp_dt.itemsize * n_comp
        out = np.empty((count, n_comp), dtype=comp_dt)
        for i in range(count):
            start = offset + i * stride
            out[i] = np.frombuffer(buf[start : start + item_bytes], dtype=comp_dt)
        arr = out.reshape(count) if n_comp == 1 else out

    if acc.get("normalized") and np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        arr = arr.astype(np.float32) / float(info.max)
    return arr


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(q).as_matrix() @ np.diag(s)
    mat[:3, 3] = t
    return mat


def load_gltf(path: str | Path) -> ModelAsset:
    """Load a .glb or .gltf file with meshes, morph targets, materials, and skeleton metadata."""
    t0 = time.perf_counter()
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"glTF file not found: {fpath}")

    raw = fpath.read_bytes()
    buffers: list[bytes] = []

    if fpath.suffix.lower() == ".glb":
        magic, version, _ = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF":
            raise ValueError(f"Invalid GLB header in {fpath.name}")
        pos = 12
        gltf: dict[str, Any] = {}
        bin_chunk = b""
        while pos < len(raw):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
            pos += 8
            chunk_data = raw[pos : pos + chunk_len]
            pos += chunk_len
            if chunk_type == 0x4E4F534A:  # JSON
                gltf = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_chunk = chunk_data
        for i, buf_desc in enumerate(gltf.get("buffers", [])):
            uri = buf_desc.get("uri")
            if uri is None and i == 0:
                buffers.append(bin_chunk)
            elif uri and uri.startswith("data:"):
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            elif uri:
                buffers.append((fpath.parent / uri).read_bytes())
    else:
        gltf = json.loads(raw.decode("utf-8"))
        for buf_desc in gltf.get("buffers", []):
            uri = buf_desc.get("uri", "")
            if uri.startswith("data:"):
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                buffers.append((fpath.parent / uri).read_bytes())

    materials: list[MaterialData] = []
    for mat in gltf.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        base = pbr.get("baseColorFactor", [0.76, 0.62, 0.54, 1.0])
        materials.append(
            MaterialData(
                name=mat.get("name", f"material_{len(materials)}"),
                diffuse_color=(float(base[0]), float(base[1]), float(base[2])),
            )
        )
    if not materials:
        materials.append(MaterialData(name="default"))

    textures_info: list[dict[str, str | bool]] = []
    for img in gltf.get("images", []):
        uri = img.get("uri", "<embedded>")
        found = uri == "<embedded>" or uri.startswith("data:") or (fpath.parent / uri).exists()
        textures_info.append({"name": img.get("name", "texture"), "path": uri, "found": found})

    # Inspect skin joints
    nodes = gltf.get("nodes", [])
    parent_map: dict[int, int] = {}
    for idx, n in enumerate(nodes):
        for ch in n.get("children", []):
            parent_map[ch] = idx

    bones: list[BoneInfo] = []
    facial_keywords = ("jaw", "eye", "brow", "lip", "mouth", "cheek", "nose", "lid", "face")
    joint_indices: set[int] = set()
    for skin in gltf.get("skins", []):
        joint_indices.update(skin.get("joints", []))
    for j in sorted(joint_indices):
        jname = nodes[j].get("name", f"joint_{j}")
        pname = nodes[parent_map[j]].get("name", f"node_{parent_map[j]}") if j in parent_map else None
        bones.append(
            BoneInfo(
                name=jname,
                parent_name=pname,
                is_facial_bone=any(k in jname.lower() for k in facial_keywords),
            )
        )

    # Traverse scene graph for world transforms
    node_world: dict[int, np.ndarray] = {}

    def walk(nid: int, parent_m: np.ndarray) -> None:
        wm = parent_m @ _node_local_matrix(nodes[nid])
        node_world[nid] = wm
        for ch in nodes[nid].get("children", []):
            walk(ch, wm)

    scenes = gltf.get("scenes", [])
    if scenes:
        scene_idx = gltf.get("scene", 0)
        for root_id in scenes[scene_idx].get("nodes", []):
            walk(root_id, np.eye(4, dtype=np.float64))
    else:
        for i in range(len(nodes)):
            if i not in parent_map:
                walk(i, np.eye(4, dtype=np.float64))

    meshes: list[MeshData] = []
    morph_by_mesh: dict[str, list[str]] = {}
    unique_morphs: list[str] = []
    seen_morphs: set[str] = set()
    total_morph_channels = 0

    gltf_meshes = gltf.get("meshes", [])
    mesh_instances: list[tuple[int, np.ndarray, str]] = []
    for nid, node in enumerate(nodes):
        if "mesh" in node:
            mid = node["mesh"]
            mname = node.get("name") or gltf_meshes[mid].get("name") or f"mesh_{mid}"
            mesh_instances.append((mid, node_world.get(nid, np.eye(4)), mname))
    if not mesh_instances:
        for mid, gm in enumerate(gltf_meshes):
            mesh_instances.append((mid, np.eye(4), gm.get("name", f"mesh_{mid}")))

    for mid, world_mat, mesh_name in mesh_instances:
        gm = gltf_meshes[mid]
        rot_3x3 = world_mat[:3, :3]
        trans = world_mat[:3, 3]
        extra_names = gm.get("extras", {}).get("targetNames", [])

        for pidx, prim in enumerate(gm.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_arr = _read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float64)
            world_verts = (pos_arr @ rot_3x3.T + trans).astype(np.float32)

            if "indices" in prim:
                idx_flat = _read_accessor(gltf, buffers, prim["indices"]).astype(np.uint32).reshape(-1)
                tris = idx_flat.reshape(-1, 3)
            else:
                tris = np.arange(len(world_verts), dtype=np.uint32).reshape(-1, 3)

            uvs = (
                _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else None
            )

            prim_names = prim.get("extras", {}).get("targetNames", extra_names)
            targets = prim.get("targets", [])
            t_names: list[str] = []
            delta_rows: list[np.ndarray] = []
            for tidx, tgt in enumerate(targets):
                if "POSITION" not in tgt:
                    continue
                tname = prim_names[tidx] if tidx < len(prim_names) else f"target_{tidx}"
                dv = _read_accessor(gltf, buffers, tgt["POSITION"]).astype(np.float64)
                dv_world = (dv @ rot_3x3.T).astype(np.float32)
                t_names.append(tname)
                delta_rows.append(dv_world.reshape(-1))
                total_morph_channels += 1
                if tname not in seen_morphs:
                    seen_morphs.add(tname)
                    unique_morphs.append(tname)

            part_name = mesh_name if len(gm.get("primitives", [])) == 1 else f"{mesh_name}_prim{pidx}"
            morph_by_mesh[part_name] = t_names
            morph_deltas = np.stack(delta_rows, axis=0).astype(np.float32) if delta_rows else None
            normals = compute_smooth_normals(world_verts, tris)

            meshes.append(
                MeshData(
                    name=part_name,
                    base_vertices=world_verts,
                    base_normals=normals,
                    indices=tris,
                    uvs=uvs,
                    material_index=int(prim.get("material", 0)),
                    morph_target_names=t_names,
                    morph_deltas=morph_deltas,
                    raw_polygon_count=len(tris),
                )
            )

    center, scale = normalize_asset_transforms(meshes, target_extent=2.0)
    bbox_min = np.min([m.base_vertices.min(axis=0) for m in meshes], axis=0) if meshes else np.zeros(3)
    bbox_max = np.max([m.base_vertices.max(axis=0) for m in meshes], axis=0) if meshes else np.zeros(3)

    supports_morph = total_morph_channels > 0
    supports_rig = any(b.is_facial_bone for b in bones)
    warnings: list[str] = []
    if not supports_morph and not supports_rig:
        warnings.append(
            "Model contains neither morph targets nor a facial bone rig. "
            "Head rotation is supported, but facial expressions require morph targets or facial rigging."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fmt = fpath.suffix.lower().lstrip(".")
    report = CompatibilityReport(
        file_path=str(fpath),
        file_format=fmt,
        file_size_bytes=fpath.stat().st_size,
        load_time_ms=elapsed_ms,
        mesh_count=len(meshes),
        total_vertices=sum(m.vertex_count for m in meshes),
        total_polygons=sum(m.raw_polygon_count for m in meshes),
        total_triangles=sum(m.triangle_count for m in meshes),
        materials=materials,
        textures=textures_info,
        bones=bones,
        morph_targets_by_mesh=morph_by_mesh,
        unique_morph_targets=unique_morphs,
        total_morph_channels=total_morph_channels,
        animation_channels=[a.get("name", f"anim_{i}") for i, a in enumerate(gltf.get("animations", []))],
        supports_morph_targets=supports_morph,
        supports_facial_rig=supports_rig,
        supports_head_rotation=len(meshes) > 0,
        warnings=warnings,
    )
    return ModelAsset(
        source_path=fpath,
        file_format=fmt,
        meshes=meshes,
        materials=materials,
        bones=bones,
        report=report,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        normalization_scale=scale,
        normalization_center=center,
    )
