"""MediaPipe FaceLandmarker wrapper, anatomical region grouping, and landmark overlay drawing."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from facial_mocap.core.geometry import (
    mediapipe_matrix_to_model_rotation,
    solve_pnp_head_pose,
)
from facial_mocap.core.types import HeadPose, LandmarkRegions, TrackingResult

logger = logging.getLogger(__name__)

# Canonical MediaPipe Face Mesh (468+10 iris = 478) anatomical region indices.
REGION_INDICES: dict[str, list[int]] = {
    "left_eye": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "right_eye": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "left_eyebrow": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    "right_eyebrow": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327],
    "outer_mouth": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
    "inner_mouth": [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
    "jaw": [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454],
    "face_contour": [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
        400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
        54, 103, 67, 109,
    ],
}

REGION_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "left_eye": (0, 255, 180),
    "right_eye": (0, 255, 180),
    "left_eyebrow": (255, 210, 60),
    "right_eyebrow": (255, 210, 60),
    "nose": (255, 170, 120),
    "outer_mouth": (80, 130, 255),
    "inner_mouth": (120, 180, 255),
    "jaw": (200, 200, 90),
    "face_contour": (140, 230, 140),
}


def extract_landmark_regions(landmarks: np.ndarray) -> LandmarkRegions:
    """Group MediaPipe 3D facial landmarks into anatomical regions."""
    n = len(landmarks)

    def pick(key: str) -> np.ndarray:
        idxs = [i for i in REGION_INDICES[key] if i < n]
        return landmarks[idxs]

    return LandmarkRegions(
        left_eye=pick("left_eye"),
        right_eye=pick("right_eye"),
        left_eyebrow=pick("left_eyebrow"),
        right_eyebrow=pick("right_eyebrow"),
        nose=pick("nose"),
        outer_mouth=pick("outer_mouth"),
        inner_mouth=pick("inner_mouth"),
        jaw=pick("jaw"),
        face_contour=pick("face_contour"),
    )


class FaceTracker:
    """MediaPipe FaceLandmarker wrapper operating in VIDEO mode with monotonic timestamps."""

    def __init__(
        self,
        model_path: str | Path,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        num_faces: int = 1,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"MediaPipe FaceLandmarker model not found: {self.model_path}")

        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts_ms: int = -1
        logger.info("MediaPipe FaceLandmarker initialized from %s", self.model_path)

    def process(
        self,
        rgb_frame: np.ndarray,
        frame_id: int,
        capture_ts: float,
        mirrored: bool = True,
    ) -> TrackingResult:
        """Run FaceLandmarker on an RGB frame and return landmarks, blendshapes, and head pose."""
        ts_ms = int(capture_ts * 1000.0)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        res = self._landmarker.detect_for_video(mp_image, ts_ms)
        tracking_ts = time.perf_counter()

        if not res.face_landmarks:
            return TrackingResult(
                frame_id=frame_id,
                capture_ts=capture_ts,
                tracking_ts=tracking_ts,
                face_detected=False,
            )

        lm_list = res.face_landmarks[0]
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
        regions = extract_landmark_regions(landmarks)

        blendshapes: dict[str, float] = {}
        if res.face_blendshapes:
            for cat in res.face_blendshapes[0]:
                if cat.category_name != "_neutral":
                    blendshapes[cat.category_name] = float(cat.score)

        head_pose: HeadPose | None = None
        mat_4x4: np.ndarray | None = None
        if res.facial_transformation_matrixes:
            mat_4x4 = np.array(res.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
            rot_m, quat, euler, trans = mediapipe_matrix_to_model_rotation(
                mat_4x4, mirrored_input=mirrored
            )
            head_pose = HeadPose(
                rotation_matrix=rot_m,
                quaternion=quat,
                euler_deg=euler,
                translation=trans,
            )
        else:
            h, w = rgb_frame.shape[:2]
            pnp = solve_pnp_head_pose(landmarks, w, h)
            if pnp is not None:
                rot_m, quat, euler, trans = pnp
                head_pose = HeadPose(
                    rotation_matrix=rot_m,
                    quaternion=quat,
                    euler_deg=euler,
                    translation=trans,
                )

        return TrackingResult(
            frame_id=frame_id,
            capture_ts=capture_ts,
            tracking_ts=tracking_ts,
            face_detected=True,
            landmarks_norm=landmarks,
            regions=regions,
            blendshapes=blendshapes,
            head_pose=head_pose,
            transform_matrix_4x4=mat_4x4,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None


def draw_tracking_overlay(
    bgr_frame: np.ndarray,
    result: TrackingResult | None,
    draw_all_points: bool = True,
    draw_regions: bool = True,
    draw_axes: bool = True,
) -> np.ndarray:
    """Render facial landmarks, anatomical contours, and orientation HUD on a BGR frame."""
    vis = bgr_frame.copy()
    h, w = vis.shape[:2]

    if result is None or not result.face_detected or result.landmarks_norm is None:
        cv2.putText(
            vis,
            "NO FACE DETECTED",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 70, 240),
            2,
            cv2.LINE_AA,
        )
        return vis

    lms = result.landmarks_norm
    if draw_all_points:
        pts_x = np.clip((lms[:, 0] * w).astype(np.int32), 0, w - 1)
        pts_y = np.clip((lms[:, 1] * h).astype(np.int32), 0, h - 1)
        for px, py in zip(pts_x, pts_y):
            vis[py, px] = (180, 220, 200)

    if draw_regions and result.regions is not None:
        closed_loops = {"left_eye", "right_eye", "outer_mouth", "inner_mouth", "face_contour"}
        for name, arr in result.regions.as_dict().items():
            if len(arr) < 2:
                continue
            pts = np.column_stack(
                [
                    np.clip((arr[:, 0] * w).astype(np.int32), 0, w - 1),
                    np.clip((arr[:, 1] * h).astype(np.int32), 0, h - 1),
                ]
            ).reshape((-1, 1, 2))
            color = REGION_COLORS_BGR.get(name, (0, 255, 0))
            cv2.polylines(vis, [pts], name in closed_loops, color, 1, cv2.LINE_AA)

    if draw_axes and result.head_pose is not None:
        # Draw simple orientation triad anchored near nose tip (landmark 1)
        nose = lms[1]
        cx, cy = int(nose[0] * w), int(nose[1] * h)
        r = result.head_pose.rotation_matrix
        axis_len = min(w, h) * 0.14
        # X=Red (right), Y=Green (up -> -image y), Z=Blue (forward)
        x_end = (int(cx + r[0, 0] * axis_len), int(cy - r[1, 0] * axis_len))
        y_end = (int(cx + r[0, 1] * axis_len), int(cy - r[1, 1] * axis_len))
        z_end = (int(cx + r[0, 2] * axis_len), int(cy - r[1, 2] * axis_len))
        cv2.line(vis, (cx, cy), x_end, (60, 60, 255), 2, cv2.LINE_AA)
        cv2.line(vis, (cx, cy), y_end, (60, 240, 60), 2, cv2.LINE_AA)
        cv2.line(vis, (cx, cy), z_end, (255, 160, 40), 2, cv2.LINE_AA)

        yaw, pitch, roll = result.head_pose.euler_deg
        cv2.putText(
            vis,
            f"Y:{yaw:+.1f} P:{pitch:+.1f} R:{roll:+.1f}",
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (90, 245, 140),
            2,
            cv2.LINE_AA,
        )

    return vis
