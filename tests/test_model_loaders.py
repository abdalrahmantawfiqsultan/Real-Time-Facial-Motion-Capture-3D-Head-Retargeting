"""Unit & integration tests for FBX, GLB, and OBJ model loaders and MorphTargetAnimator."""

from pathlib import Path

import numpy as np

from facial_mocap.config import PROJECT_ROOT
from facial_mocap.evaluation.experiments import _create_reference_glb_and_obj
from facial_mocap.model import ModelLoader, MorphTargetAnimator


def test_load_real_metahuman_fbx():
    fbx_path = PROJECT_ROOT / "metaHumanHead_52shapekeys_01.fbx"
    asset = ModelLoader.load(fbx_path)
    rep = asset.report

    assert rep.file_format == "fbx"
    assert rep.mesh_count == 4
    assert rep.total_vertices == 29835
    assert rep.total_polygons == 29890
    assert rep.total_morph_channels == 64
    assert len(rep.unique_morph_targets) == 51
    assert rep.supports_morph_targets is True
    assert rep.supports_facial_rig is False
    assert rep.supports_head_rotation is True
    assert "jawOpen" in asset.unique_morph_target_names
    assert "eyeBlinkLeft" in asset.unique_morph_target_names
    assert "mouthSmileRight" in asset.unique_morph_target_names


def test_metahuman_fbx_morph_broadcasting():
    fbx_path = PROJECT_ROOT / "metaHumanHead_52shapekeys_01.fbx"
    asset = ModelLoader.load(fbx_path)
    animator = MorphTargetAnimator(asset)
    animator.apply_pose({"jawOpen": 1.0})

    # Both head_lod0_ORIGINAL and teeth_ORIGINAL carry jawOpen and must deform
    deformed_meshes = []
    for st in animator.states:
        max_disp = float(np.linalg.norm(st.vertices - st.mesh.base_vertices, axis=1).max())
        if max_disp > 0.05:
            deformed_meshes.append(st.mesh.name)
    assert "head_lod0_ORIGINAL" in deformed_meshes
    assert "teeth_ORIGINAL" in deformed_meshes


def test_load_glb_and_obj_formats(tmp_path: Path):
    glb_path, obj_path = _create_reference_glb_and_obj(tmp_path)

    glb_asset = ModelLoader.load(glb_path)
    assert glb_asset.report.supports_morph_targets is True
    assert glb_asset.report.unique_morph_targets == ["jawOpen", "mouthSmileLeft", "mouthSmileRight"]

    obj_asset = ModelLoader.load(obj_path)
    assert obj_asset.report.supports_morph_targets is False
    assert obj_asset.report.supports_facial_rig is False
    assert obj_asset.report.supports_head_rotation is True
    assert len(obj_asset.report.warnings) >= 1
