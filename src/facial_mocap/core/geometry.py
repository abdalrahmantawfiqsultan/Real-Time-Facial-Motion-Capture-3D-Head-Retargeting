"""3D rotation mathematics, quaternion SLERP, coordinate transforms, and PnP pose estimation."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# Canonical 3D face model points (mm-scaled, centered near nose bridge) for PnP fallback.
# Indices correspond to MediaPipe FaceMesh landmarks:
# 1 (nose tip), 152 (chin), 33 (left eye outer), 263 (right eye outer), 61 (left mouth), 291 (right mouth).
PNP_LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]
PNP_CANONICAL_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip
        [0.0, -63.6, -12.5],      # Chin
        [-43.3, 32.7, -26.0],     # Left eye left corner
        [43.3, 32.7, -26.0],      # Right eye right corner
        [-28.9, -28.9, -24.1],    # Left mouth corner
        [28.9, -28.9, -24.1],     # Right mouth corner
    ],
    dtype=np.float64,
)


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    """Return unit quaternion in [x, y, z, w] convention."""
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q = q / norm
    if q[3] < 0.0:
        q = -q
    return q


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) in [x, y, z, w] format."""
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for [x, y, z, w] quaternions."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quaternion_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angular distance in degrees between two unit quaternions."""
    q1n = normalize_quaternion(q1)
    q2n = normalize_quaternion(q2)
    dot = float(np.clip(abs(np.dot(q1n, q2n)), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def slerp_quaternion(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Shortest-path spherical linear interpolation between unit quaternions [x, y, z, w]."""
    t = float(np.clip(t, 0.0, 1.0))
    qa = normalize_quaternion(q0)
    qb = normalize_quaternion(q1)

    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot

    if dot > 0.9995:
        return normalize_quaternion(qa + t * (qb - qa))

    dot = float(np.clip(dot, -1.0, 1.0))
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * t
    sin_theta = np.sin(theta)

    s0 = np.cos(theta) - dot * sin_theta / sin_theta_0
    s1 = sin_theta / sin_theta_0
    return normalize_quaternion(s0 * qa + s1 * qb)


def rotation_matrix_to_quaternion(mat: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix (orthonormalized via SVD) to [x, y, z, w] quaternion."""
    m = np.asarray(mat, dtype=np.float64)[:3, :3]
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return normalize_quaternion(Rotation.from_matrix(r).as_quat())


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion to 3x3 rotation matrix."""
    return Rotation.from_quat(normalize_quaternion(q)).as_matrix()


def rotation_matrix_to_euler_deg(mat: np.ndarray) -> tuple[float, float, float]:
    """Decompose 3x3 rotation matrix into (yaw, pitch, roll) in degrees (intrinsic YXZ)."""
    m = np.asarray(mat, dtype=np.float64)[:3, :3]
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    # Intrinsic YXZ order: [yaw (Y), pitch (X), roll (Z)]
    yaw, pitch, roll = Rotation.from_matrix(r).as_euler("YXZ", degrees=True)
    return float(yaw), float(pitch), float(roll)


def euler_deg_to_quaternion(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Compose (yaw, pitch, roll) in degrees (intrinsic YXZ) into [x, y, z, w] quaternion."""
    q = Rotation.from_euler("YXZ", [yaw, pitch, roll], degrees=True).as_quat()
    return normalize_quaternion(q)


def mediapipe_matrix_to_model_rotation(
    mat_4x4: np.ndarray,
    mirrored_input: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], np.ndarray]:
    """Convert MediaPipe facial transformation matrix to OpenGL Y-up +Z-front model coordinates.

    MediaPipe's canonical face frame faces +Z in camera space (Y-up, X-right in image space
    after metric projection). Because the webcam preview is horizontally mirrored by default,
    mirroring the input flips yaw and roll relative to the viewer's perspective.
    """
    m = np.asarray(mat_4x4, dtype=np.float64)
    rot_raw = m[:3, :3]
    trans = m[:3, 3].copy()

    yaw, pitch, roll = rotation_matrix_to_euler_deg(rot_raw)
    # In MediaPipe's camera space, turning head right gives negative yaw depending on mirror mode;
    # align to OpenGL right-handed +Y up, +Z toward viewer:
    if mirrored_input:
        yaw = yaw
        pitch = -pitch
        roll = -roll
    else:
        yaw = -yaw
        pitch = -pitch
        roll = roll

    q = euler_deg_to_quaternion(yaw, pitch, roll)
    rot_model = quaternion_to_rotation_matrix(q)
    return rot_model, q, (yaw, pitch, roll), trans


def apply_rotation_controls(
    euler_deg: tuple[float, float, float],
    sensitivity: float = 1.0,
    invert_yaw: bool = False,
    invert_pitch: bool = False,
    invert_roll: bool = False,
    yaw_offset_deg: float = 0.0,
    pitch_offset_deg: float = 0.0,
    roll_offset_deg: float = 0.0,
    max_yaw_deg: float = 65.0,
    max_pitch_deg: float = 50.0,
    max_roll_deg: float = 45.0,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Apply axis inversion, sensitivity scaling, offsets, and safe angle limits."""
    yaw, pitch, roll = euler_deg
    if invert_yaw:
        yaw = -yaw
    if invert_pitch:
        pitch = -pitch
    if invert_roll:
        roll = -roll

    yaw = float(np.clip(yaw * sensitivity + yaw_offset_deg, -max_yaw_deg, max_yaw_deg))
    pitch = float(np.clip(pitch * sensitivity + pitch_offset_deg, -max_pitch_deg, max_pitch_deg))
    roll = float(np.clip(roll * sensitivity + roll_offset_deg, -max_roll_deg, max_roll_deg))
    q = euler_deg_to_quaternion(yaw, pitch, roll)
    return q, (yaw, pitch, roll)


def solve_pnp_head_pose(
    landmarks_norm: np.ndarray,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], np.ndarray] | None:
    """Fallback 6-DoF head pose estimation via OpenCV solvePnP when transform matrix is unavailable."""
    if landmarks_norm is None or len(landmarks_norm) < 468:
        return None
    img_pts = np.array(
        [
            [landmarks_norm[idx, 0] * image_width, landmarks_norm[idx, 1] * image_height]
            for idx in PNP_LANDMARK_INDICES
        ],
        dtype=np.float64,
    )
    focal = float(max(image_width, image_height))
    cam_matrix = np.array(
        [[focal, 0.0, image_width * 0.5], [0.0, focal, image_height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        PNP_CANONICAL_POINTS, img_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None
    rot_mat, _ = cv2.Rodrigues(rvec)
    q = rotation_matrix_to_quaternion(rot_mat)
    euler = rotation_matrix_to_euler_deg(rot_mat)
    return rot_mat, q, euler, tvec.reshape(3)
