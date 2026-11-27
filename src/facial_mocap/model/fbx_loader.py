"""Pure-Python Kaydara FBX Binary (v7100-7700) loader with morph targets, transforms, and inspection."""

from __future__ import annotations

import logging
import struct
import time
import zlib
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

_FBX_MAGIC = b"Kaydara FBX Binary  \x00"


def _read_prop(data: bytes, pos: int) -> tuple[Any, int]:
    ptype = chr(data[pos])
    pos += 1
    if ptype == "Y":
        val = struct.unpack_from("<h", data, pos)[0]
        return val, pos + 2
    if ptype == "C":
        return bool(data[pos]), pos + 1
    if ptype == "I":
        val = struct.unpack_from("<i", data, pos)[0]
        return val, pos + 4
    if ptype == "F":
        val = struct.unpack_from("<f", data, pos)[0]
        return val, pos + 4
    if ptype == "D":
        val = struct.unpack_from("<d", data, pos)[0]
        return val, pos + 8
    if ptype == "L":
        val = struct.unpack_from("<q", data, pos)[0]
        return val, pos + 8
    if ptype in ("S", "R"):
        length = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        raw = data[pos : pos + length]
        pos += length
        val = raw.decode("utf-8", errors="replace") if ptype == "S" else raw
        return val, pos
    if ptype in ("f", "d", "l", "i", "b"):
        arr_len, encoding, comp_len = struct.unpack_from("<III", data, pos)
        pos += 12
        raw = data[pos : pos + comp_len]
        pos += comp_len
        if encoding == 1:
            raw = zlib.decompress(raw)
        dtype = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "u1"}[ptype]
        arr = np.frombuffer(raw, dtype=dtype, count=arr_len).copy()
        return arr, pos
    raise ValueError(f"Unsupported FBX property type '{ptype}' at offset {pos - 1}")


def _read_node(data: bytes, pos: int, is_64: bool) -> tuple[tuple[str, list[Any], list[Any]] | None, int]:
    if is_64:
        end_offset, num_props, prop_len = struct.unpack_from("<QQQ", data, pos)
        pos += 24
        null_len = 25
    else:
        end_offset, num_props, prop_len = struct.unpack_from("<III", data, pos)
        pos += 12
        null_len = 13

    name_len = data[pos]
    pos += 1
    if end_offset == 0 and num_props == 0 and prop_len == 0 and name_len == 0:
        return None, pos

    name = data[pos : pos + name_len].decode("ascii", errors="replace")
    pos += name_len

    props: list[Any] = []
    for _ in range(num_props):
        val, pos = _read_prop(data, pos)
        props.append(val)

    children: list[Any] = []
    while pos < end_offset:
        if end_offset - pos == null_len and data[pos:end_offset] == b"\x00" * null_len:
            pos = end_offset
            break
        child, pos = _read_node(data, pos, is_64)
        if child is None:
            pos = end_offset
            break
        children.append(child)

    return (name, props, children), end_offset


def _clean_name(raw_name: Any) -> str:
    if not isinstance(raw_name, str):
        return str(raw_name)
    return raw_name.split("\x00", 1)[0]


def _parse_properties70(node_children: list[Any]) -> dict[str, list[Any]]:
    props: dict[str, list[Any]] = {}
    for ch in node_children:
        if ch[0] == "Properties70":
            for p in ch[2]:
                if p[1]:
                    props[str(p[1][0])] = p[1][4:]
    return props


def _euler_xyz_matrix(deg: list[float] | tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = deg
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


def _model_local_matrix(p70: dict[str, list[Any]]) -> np.ndarray:
    t = np.array(p70.get("Lcl Translation", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    r_pre = np.array(p70.get("PreRotation", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    r = np.array(p70.get("Lcl Rotation", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    r_post = np.array(p70.get("PostRotation", [0.0, 0.0, 0.0])[:3], dtype=np.float64)
    s = np.array(p70.get("Lcl Scaling", [1.0, 1.0, 1.0])[:3], dtype=np.float64)

    mat_t = np.eye(4, dtype=np.float64)
    mat_t[:3, 3] = t

    mat_r = np.eye(4, dtype=np.float64)
    mat_r[:3, :3] = _euler_xyz_matrix(r_pre) @ _euler_xyz_matrix(r) @ _euler_xyz_matrix(r_post)

    mat_s = np.diag([s[0], s[1], s[2], 1.0])
    return mat_t @ mat_r @ mat_s


def _triangulate_polygon_vertex_index(pvi: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert FBX PolygonVertexIndex (negative end-of-poly marker = ~idx) into triangles."""
    tris: list[tuple[int, int, int]] = []
    poly: list[int] = []
    poly_count = 0

    for raw_idx in pvi.tolist():
        if raw_idx < 0:
            poly.append(~raw_idx)
            poly_count += 1
            if len(poly) >= 3:
                v0 = poly[0]
                for i in range(1, len(poly) - 1):
                    tris.append((v0, poly[i], poly[i + 1]))
            poly.clear()
        else:
            poly.append(raw_idx)

    if not tris:
        return np.zeros((0, 3), dtype=np.uint32), poly_count
    return np.asarray(tris, dtype=np.uint32), poly_count


def _extract_uvs(geom_children: list[Any], num_verts: int, pvi: np.ndarray) -> np.ndarray | None:
    for ch in geom_children:
        if ch[0] != "LayerElementUV":
            continue
        sub = {sc[0]: sc for sc in ch[2]}
        uv_node = sub.get("UV")
        if not uv_node or not uv_node[1]:
            continue
        uv_arr = np.asarray(uv_node[1][0], dtype=np.float32).reshape(-1, 2)
        mapping = sub.get("MappingInformationType", (None, [""]))[1][0]
        ref = sub.get("ReferenceInformationType", (None, [""]))[1][0]

        out = np.zeros((num_verts, 2), dtype=np.float32)
        if mapping == "ByVertice" and len(uv_arr) >= num_verts:
            return uv_arr[:num_verts]
        if mapping == "ByPolygonVertex":
            idx_node = sub.get("UVIndex")
            uv_indices = (
                np.asarray(idx_node[1][0], dtype=np.int64)
                if (ref == "IndexToDirect" and idx_node and idx_node[1])
                else np.arange(len(pvi), dtype=np.int64)
            )
            vert_indices = np.where(pvi < 0, ~pvi, pvi)
            limit = min(len(vert_indices), len(uv_indices))
            valid = (uv_indices[:limit] >= 0) & (uv_indices[:limit] < len(uv_arr))
            out[vert_indices[:limit][valid]] = uv_arr[uv_indices[:limit][valid]]
            return out
    return None


def load_fbx(path: str | Path) -> ModelAsset:
    """Load a binary FBX 3D model with full hierarchy transforms, morph targets, and inspection."""
    t0 = time.perf_counter()
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"FBX file not found: {fpath}")

    data = fpath.read_bytes()
    if not data.startswith(_FBX_MAGIC):
        raise ValueError(
            f"{fpath.name} is not a Kaydara FBX Binary file (ASCII FBX is not supported)."
        )

    version = struct.unpack_from("<I", data, 23)[0]
    is_64 = version >= 7500
    pos = 27
    top_nodes: dict[str, Any] = {}
    end_limit = len(data) - 160
    while pos < end_limit:
        node, pos = _read_node(data, pos, is_64)
        if node is None:
            break
        top_nodes[node[0]] = node

    if "Objects" not in top_nodes or "Connections" not in top_nodes:
        raise ValueError(f"FBX file {fpath.name} is missing Objects or Connections sections.")

    objs: dict[int, tuple[str, list[Any], list[Any]]] = {}
    for child in top_nodes["Objects"][2]:
        if child[1]:
            objs[int(child[1][0])] = child

    child_to_parents: dict[int, list[tuple[str, int, str | None]]] = {}
    parent_to_children: dict[int, list[tuple[str, int, str | None]]] = {}
    for conn in top_nodes["Connections"][2]:
        cprops = conn[1]
        if len(cprops) < 3:
            continue
        ctype = str(cprops[0])
        cid = int(cprops[1])
        pid = int(cprops[2])
        prop_name = str(cprops[3]) if len(cprops) > 3 else None
        child_to_parents.setdefault(cid, []).append((ctype, pid, prop_name))
        parent_to_children.setdefault(pid, []).append((ctype, cid, prop_name))

    # Compute world transform for every Model node via DFS from root (id=0)
    model_world_mats: dict[int, np.ndarray] = {0: np.eye(4, dtype=np.float64)}

    def traverse_models(parent_id: int, parent_mat: np.ndarray) -> None:
        for _, cid, _ in parent_to_children.get(parent_id, []):
            obj = objs.get(cid)
            if obj and obj[0] == "Model":
                p70 = _parse_properties70(obj[2])
                world_mat = parent_mat @ _model_local_matrix(p70)
                model_world_mats[cid] = world_mat
                traverse_models(cid, world_mat)

    traverse_models(0, np.eye(4, dtype=np.float64))

    # Inspect materials & textures
    materials: list[MaterialData] = []
    material_id_to_idx: dict[int, int] = {}
    textures_info: list[dict[str, str | bool]] = []
    tex_by_id: dict[int, tuple[str, bool]] = {}

    for oid, obj in objs.items():
        if obj[0] == "Texture":
            tname = _clean_name(obj[1][1])
            rel_path = ""
            for ch in obj[2]:
                if ch[0] in ("RelativeFilename", "FileName", "Filename") and ch[1]:
                    rel_path = str(ch[1][0])
                    break
            resolved = (fpath.parent / rel_path) if rel_path else None
            found = bool(resolved and resolved.exists())
            if not found and rel_path:
                cand = fpath.parent / Path(rel_path).name
                found = cand.exists()
            tex_by_id[oid] = (rel_path, found)
            textures_info.append({"name": tname, "path": rel_path, "found": found})

    for oid, obj in objs.items():
        if obj[0] == "Material":
            mname = _clean_name(obj[1][1])
            p70 = _parse_properties70(obj[2])
            diff = tuple(float(x) for x in p70.get("DiffuseColor", [0.76, 0.62, 0.54])[:3])
            spec = tuple(float(x) for x in p70.get("SpecularColor", [0.35, 0.35, 0.35])[:3])
            shin = float(p70.get("Shininess", [24.0])[0])
            tex_path: str | None = None
            tex_found = False
            for _, cid, _ in parent_to_children.get(oid, []):
                if cid in tex_by_id:
                    tex_path, tex_found = tex_by_id[cid]
                    break
            material_id_to_idx[oid] = len(materials)
            materials.append(
                MaterialData(
                    name=mname,
                    diffuse_color=diff,
                    specular_color=spec,
                    shininess=shin,
                    texture_path=tex_path,
                    texture_found=tex_found,
                )
            )

    if not materials:
        materials.append(MaterialData(name="default"))

    # Inspect skeleton / bones
    bones: list[BoneInfo] = []
    facial_keywords = ("jaw", "eye", "brow", "lip", "mouth", "cheek", "nose", "lid", "tongue", "face")
    for oid, obj in objs.items():
        if obj[0] == "Model" and len(obj[1]) > 2 and obj[1][2] == "LimbNode":
            bname = _clean_name(obj[1][1])
            parent_name = None
            for _, pid, _ in child_to_parents.get(oid, []):
                pobj = objs.get(pid)
                if pobj and pobj[0] == "Model":
                    parent_name = _clean_name(pobj[1][1])
                    break
            is_facial = any(kw in bname.lower() for kw in facial_keywords)
            bones.append(BoneInfo(name=bname, parent_name=parent_name, is_facial_bone=is_facial))

    # Inspect animation curves
    anim_channels: list[str] = []
    for obj in objs.values():
        if obj[0] == "AnimationCurveNode":
            cname = _clean_name(obj[1][1])
            if cname:
                anim_channels.append(cname)

    # Load meshes and attach BlendShape -> BlendShapeChannel -> Shape deformers
    meshes: list[MeshData] = []
    morph_by_mesh: dict[str, list[str]] = {}
    unique_morphs: list[str] = []
    seen_morphs: set[str] = set()
    total_morph_channels = 0
    total_polys = 0

    for oid, obj in objs.items():
        if obj[0] != "Geometry" or len(obj[1]) <= 2 or obj[1][2] != "Mesh":
            continue

        verts_node = [ch for ch in obj[2] if ch[0] == "Vertices"]
        pvi_node = [ch for ch in obj[2] if ch[0] == "PolygonVertexIndex"]
        if not verts_node or not pvi_node:
            continue

        raw_verts = np.asarray(verts_node[0][1][0], dtype=np.float64).reshape(-1, 3)
        pvi = np.asarray(pvi_node[0][1][0], dtype=np.int64)
        tris, poly_count = _triangulate_polygon_vertex_index(pvi)
        total_polys += poly_count
        uvs = _extract_uvs(obj[2], len(raw_verts), pvi)

        # Find owning Model node for world transform & material
        model_id = None
        mesh_name = _clean_name(obj[1][1])
        for _, pid, _ in child_to_parents.get(oid, []):
            pobj = objs.get(pid)
            if pobj and pobj[0] == "Model":
                model_id = pid
                mesh_name = _clean_name(pobj[1][1])
                break

        world_mat = model_world_mats.get(model_id, np.eye(4, dtype=np.float64))
        rot_3x3 = world_mat[:3, :3]
        trans = world_mat[:3, 3]
        world_verts = (raw_verts @ rot_3x3.T + trans).astype(np.float32)

        mat_idx = 0
        if model_id is not None:
            for _, cid, _ in parent_to_children.get(model_id, []):
                if cid in material_id_to_idx:
                    mat_idx = material_id_to_idx[cid]
                    break

        # Collect BlendShapeChannels attached to this mesh geometry
        target_names: list[str] = []
        delta_rows: list[np.ndarray] = []
        n_verts = len(raw_verts)

        for _, did, _ in parent_to_children.get(oid, []):
            dobj = objs.get(did)
            if not dobj or dobj[0] != "Deformer" or len(dobj[1]) <= 2 or dobj[1][2] != "BlendShape":
                continue
            for _, ch_id, _ in parent_to_children.get(did, []):
                ch_obj = objs.get(ch_id)
                if not ch_obj or ch_obj[0] != "Deformer" or len(ch_obj[1]) <= 2 or ch_obj[1][2] != "BlendShapeChannel":
                    continue
                ch_name = _clean_name(ch_obj[1][1])

                # Find linked Shape geometry
                shape_obj = None
                for _, sid, _ in parent_to_children.get(ch_id, []):
                    sobj = objs.get(sid)
                    if sobj and sobj[0] == "Geometry" and len(sobj[1]) > 2 and sobj[1][2] == "Shape":
                        shape_obj = sobj
                        break
                if shape_obj is None:
                    continue

                idx_nodes = [sc for sc in shape_obj[2] if sc[0] == "Indexes"]
                dv_nodes = [sc for sc in shape_obj[2] if sc[0] == "Vertices"]
                if not idx_nodes or not dv_nodes:
                    continue

                s_idx = np.asarray(idx_nodes[0][1][0], dtype=np.int64)
                s_dv = np.asarray(dv_nodes[0][1][0], dtype=np.float64).reshape(-1, 3)
                # Apply mesh rotation (no translation) to delta vectors
                s_dv_world = (s_dv @ rot_3x3.T).astype(np.float32)

                dense_dv = np.zeros((n_verts, 3), dtype=np.float32)
                valid = (s_idx >= 0) & (s_idx < n_verts)
                dense_dv[s_idx[valid]] = s_dv_world[valid]

                target_names.append(ch_name)
                delta_rows.append(dense_dv.reshape(-1))
                total_morph_channels += 1
                if ch_name not in seen_morphs:
                    seen_morphs.add(ch_name)
                    unique_morphs.append(ch_name)

        morph_deltas = np.stack(delta_rows, axis=0).astype(np.float32) if delta_rows else None
        normals = compute_smooth_normals(world_verts, tris)
        morph_by_mesh[mesh_name] = target_names

        meshes.append(
            MeshData(
                name=mesh_name,
                base_vertices=world_verts,
                base_normals=normals,
                indices=tris,
                uvs=uvs,
                material_index=mat_idx,
                morph_target_names=target_names,
                morph_deltas=morph_deltas,
                raw_polygon_count=poly_count,
            )
        )

    center, scale = normalize_asset_transforms(meshes, target_extent=2.0)
    bbox_min = np.min([m.base_vertices.min(axis=0) for m in meshes], axis=0) if meshes else np.zeros(3)
    bbox_max = np.max([m.base_vertices.max(axis=0) for m in meshes], axis=0) if meshes else np.zeros(3)

    warnings: list[str] = []
    missing_textures = [t["path"] for t in textures_info if not t["found"] and t["path"]]
    if missing_textures:
        warnings.append(
            f"{len(missing_textures)} external texture file(s) not embedded or missing on disk "
            f"(e.g., '{Path(str(missing_textures[0])).name}'); using procedural Blinn-Phong material colors."
        )

    supports_morph = total_morph_channels > 0
    supports_rig = any(b.is_facial_bone for b in bones)
    if not supports_morph and not supports_rig:
        warnings.append(
            "Model contains neither morph targets nor a facial bone rig. "
            "Head rotation is supported, but facial expressions require morph targets or facial rigging."
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = CompatibilityReport(
        file_path=str(fpath),
        file_format="fbx",
        file_size_bytes=fpath.stat().st_size,
        load_time_ms=elapsed_ms,
        mesh_count=len(meshes),
        total_vertices=sum(m.vertex_count for m in meshes),
        total_polygons=total_polys,
        total_triangles=sum(m.triangle_count for m in meshes),
        materials=materials,
        textures=textures_info,
        bones=bones,
        morph_targets_by_mesh=morph_by_mesh,
        unique_morph_targets=unique_morphs,
        total_morph_channels=total_morph_channels,
        animation_channels=anim_channels,
        supports_morph_targets=supports_morph,
        supports_facial_rig=supports_rig,
        supports_head_rotation=len(meshes) > 0,
        warnings=warnings,
    )
    logger.info(
        "Loaded FBX '%s': %d meshes, %d verts, %d morph channels (%d unique) in %.1f ms",
        fpath.name,
        report.mesh_count,
        report.total_vertices,
        report.total_morph_channels,
        len(report.unique_morph_targets),
        elapsed_ms,
    )
    return ModelAsset(
        source_path=fpath,
        file_format="fbx",
        meshes=meshes,
        materials=materials,
        bones=bones,
        report=report,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        normalization_scale=scale,
        normalization_center=center,
    )
