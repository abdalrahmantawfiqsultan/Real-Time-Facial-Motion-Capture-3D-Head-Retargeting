"""Unit tests for 3D rotation math, quaternion SLERP, coordinate transform, and controls."""

import numpy as np
import pytest

from facial_mocap.core.geometry import (
    apply_rotation_controls,
    euler_deg_to_quaternion,
    mediapipe_matrix_to_model_rotation,
    normalize_quaternion,
    quaternion_angle_deg,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_euler_deg,
    rotation_matrix_to_quaternion,
    slerp_quaternion,
)


def test_euler_quaternion_round_trip():
    for yaw, pitch, roll in [(0.0, 0.0, 0.0), (25.0, -15.0, 10.0), (-40.0, 30.0, -20.0)]:
        q = euler_deg_to_quaternion(yaw, pitch, roll)
        assert pytest.approx(np.linalg.norm(q), abs=1e-6) == 1.0
        r = quaternion_to_rotation_matrix(q)
        y2, p2, r2 = rotation_matrix_to_euler_deg(r)
        assert pytest.approx(y2, abs=1e-4) == yaw
        assert pytest.approx(p2, abs=1e-4) == pitch
        assert pytest.approx(r2, abs=1e-4) == roll


def test_quaternion_conjugate_inverse():
    q = euler_deg_to_quaternion(30.0, -20.0, 12.0)
    q_inv = quaternion_conjugate(q)
    ident = quaternion_multiply(q, q_inv)
    assert pytest.approx(quaternion_angle_deg(ident, np.array([0, 0, 0, 1])), abs=1e-5) == 0.0


def test_slerp_endpoints_and_midpoint():
    q0 = euler_deg_to_quaternion(0.0, 0.0, 0.0)
    q1 = euler_deg_to_quaternion(40.0, 0.0, 0.0)
    assert pytest.approx(quaternion_angle_deg(slerp_quaternion(q0, q1, 0.0), q0), abs=1e-5) == 0.0
    assert pytest.approx(quaternion_angle_deg(slerp_quaternion(q0, q1, 1.0), q1), abs=1e-5) == 0.0
    mid = slerp_quaternion(q0, q1, 0.5)
    yaw_mid, _, _ = rotation_matrix_to_euler_deg(quaternion_to_rotation_matrix(mid))
    assert pytest.approx(yaw_mid, abs=1e-4) == 20.0


def test_slerp_shortest_path_opposite_hemisphere():
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = -euler_deg_to_quaternion(10.0, 0.0, 0.0)
    mid = slerp_quaternion(q0, q1, 0.5)
    assert quaternion_angle_deg(q0, mid) < 10.0


def test_rotation_controls_invert_offset_and_limits():
    q, (y, p, r) = apply_rotation_controls(
        (50.0, 60.0, -30.0),
        sensitivity=1.5,
        invert_yaw=True,
        yaw_offset_deg=5.0,
        max_yaw_deg=65.0,
        max_pitch_deg=50.0,
        max_roll_deg=45.0,
    )
    assert pytest.approx(np.linalg.norm(q), abs=1e-6) == 1.0
    assert y == -65.0  # -50 * 1.5 + 5 = -70 -> clamped to -65
    assert p == 50.0   # 60 * 1.5 = 90 -> clamped to 50
    assert r == -45.0  # -30 * 1.5 = -45


def test_mediapipe_matrix_conversion():
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quaternion_to_rotation_matrix(euler_deg_to_quaternion(20.0, 10.0, -5.0))
    rot_m, q, euler, trans = mediapipe_matrix_to_model_rotation(mat, mirrored_input=True)
    assert rot_m.shape == (3, 3)
    assert pytest.approx(np.linalg.norm(q), abs=1e-6) == 1.0
    assert len(euler) == 3
    assert trans.shape == (3,)
