"""Unit tests for evaluation metrics and headless retargeting-to-morph integration."""

import numpy as np
import pytest

from facial_mocap.config import PROJECT_ROOT, load_config
from facial_mocap.core import camera as camera_mod
from facial_mocap.core.camera import CameraDeviceInfo, select_best_camera_index
from facial_mocap.core.geometry import euler_deg_to_quaternion
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.types import HeadPose, TrackingResult
from facial_mocap.evaluation.metrics import (
    compute_expression_activation_accuracy,
    compute_fps,
    compute_head_pose_angular_error,
    compute_jitter,
    compute_latency_stats,
    compute_normalized_landmark_error,
    compute_tracking_success_rate,
)
from facial_mocap.model import ModelLoader, MorphTargetAnimator


def test_metrics_calculations():
    assert pytest.approx(compute_fps([0.0, 0.1, 0.2, 0.3]), abs=1e-5) == 10.0
    lat = compute_latency_stats([10.0, 20.0, 30.0, 40.0])
    assert lat["mean_ms"] == 25.0
    assert lat["max_ms"] == 40.0
    assert compute_tracking_success_rate([1, 1, 0, 1]) == 75.0

    gt = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    pred = gt + 0.05
    nme = compute_normalized_landmark_error(pred, gt)
    assert nme > 0.0

    err = compute_head_pose_angular_error((10.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert pytest.approx(err["geodesic_err_deg"], abs=1e-4) == 10.0

    jit = compute_jitter([0.0, 0.1, -0.1, 0.1, -0.1])
    assert jit["rms_vel"] > 0.0

    act = compute_expression_activation_accuracy([0.0, 0.1, 0.6, 0.8], [0, 0, 1, 1], threshold=0.25)
    assert act["accuracy"] == 100.0
    assert act["f1"] == 100.0


def test_headless_pipeline_to_metahuman_animator():
    cfg = load_config()
    asset = ModelLoader.load(PROJECT_ROOT / "metaHumanHead_52shapekeys_01.fbx")
    retargeter = FacialRetargeter(cfg.retargeting)
    retargeter.set_available_targets(asset.unique_morph_target_names)
    animator = MorphTargetAnimator(asset)

    q = euler_deg_to_quaternion(18.0, -6.0, 3.0)
    trk = TrackingResult(
        frame_id=42,
        capture_ts=1.000,
        tracking_ts=1.012,
        face_detected=True,
        blendshapes={"jawOpen": 0.75, "mouthSmileLeft": 0.6, "eyeBlinkRight": 0.9},
        head_pose=HeadPose(rotation_matrix=np.eye(3), quaternion=q, euler_deg=(18.0, -6.0, 3.0)),
    )
    pose = retargeter.process(trk)
    eval_ms = animator.apply_pose(pose.morph_weights, pose.head_quaternion)
    assert eval_ms < 200.0
    head_state = next(s for s in animator.states if s.mesh.name == "head_lod0_ORIGINAL")
    assert np.linalg.norm(head_state.vertices - head_state.mesh.base_vertices, axis=1).max() > 0.02


def test_select_best_camera_skips_virtual_solid_camera(monkeypatch):
    fake_devices = [
        CameraDeviceInfo(index=0, is_live=False, label="Camera 0 (Virtual/Solid)", width=640, height=480, std_mean=0.0),
        CameraDeviceInfo(index=1, is_live=True, label="Camera 1 (Live)", width=640, height=480, std_mean=55.0),
    ]
    monkeypatch.setattr(camera_mod, "probe_cameras", lambda max_index=4: fake_devices)
    assert select_best_camera_index(preferred_index=0, auto_select_live=True) == 1
    assert select_best_camera_index(preferred_index=0, auto_select_live=False) == 0
