"""Unit tests for expression retargeting, alias resolution, deadzone, mirroring, and calibration."""

import time
import numpy as np
import pytest

from facial_mocap.config import RetargetingConfig
from facial_mocap.core.calibration import CalibrationManager
from facial_mocap.core.geometry import euler_deg_to_quaternion, quaternion_angle_deg
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.types import HeadPose, TrackingResult


def test_calibration_removes_resting_head_offset():
    cal = CalibrationManager(sample_frames=3)
    cal.start_calibration()
    neutral_q = euler_deg_to_quaternion(12.0, -8.0, 4.0)
    for _ in range(2):
        assert cal.feed(neutral_q, {"jawOpen": 0.05}) is False
    assert cal.feed(neutral_q, {"jawOpen": 0.05}) is True

    rel_q = cal.apply_head_calibration(neutral_q)
    assert pytest.approx(quaternion_angle_deg(rel_q, np.array([0, 0, 0, 1])), abs=1e-4) == 0.0

    cal_expr = cal.apply_expression_calibration({"jawOpen": 0.05})
    assert pytest.approx(cal_expr["jawOpen"], abs=1e-5) == 0.0


def test_retargeting_alias_resolution_and_mirroring():
    cfg = RetargetingConfig(mirror_expressions=True, expression_sensitivity=1.0)
    ret = FacialRetargeter(config=cfg)
    ret.set_available_targets(["eye_blink_l", "eye_blink_r", "jaw_open"])

    mapped = ret.map_expressions({"eyeBlinkLeft": 0.8, "jawOpen": 0.01})
    # Mirrored: eyeBlinkLeft source reads eyeBlinkRight (0.0); jawOpen (0.01) < deadzone (0.02) -> 0.0
    assert mapped["eye_blink_l"] == 0.0
    assert mapped["jaw_open"] == 0.0

    mapped2 = ret.map_expressions({"eyeBlinkRight": 0.85})
    assert mapped2["eye_blink_l"] > 0.7


def test_retargeter_process_respects_disable_flags():
    cfg = RetargetingConfig(enable_expressions=False, enable_head_rotation=False)
    ret = FacialRetargeter(config=cfg)
    q = euler_deg_to_quaternion(30.0, 15.0, 10.0)
    trk = TrackingResult(
        frame_id=1,
        capture_ts=time.perf_counter(),
        tracking_ts=time.perf_counter(),
        face_detected=True,
        blendshapes={"jawOpen": 0.9},
        head_pose=HeadPose(rotation_matrix=np.eye(3), quaternion=q, euler_deg=(30.0, 15.0, 10.0)),
    )
    pose = ret.process(trk)
    assert pose.morph_weights == {}
    assert pytest.approx(quaternion_angle_deg(pose.head_quaternion, np.array([0, 0, 0, 1])), abs=1e-5) == 0.0
