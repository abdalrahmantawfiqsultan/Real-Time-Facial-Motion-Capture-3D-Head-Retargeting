"""Quantitative evaluation metrics for facial tracking, retargeting, smoothing, and runtime performance."""

from __future__ import annotations

import numpy as np

from facial_mocap.core.geometry import euler_deg_to_quaternion, quaternion_angle_deg


def compute_fps(timestamps_s: np.ndarray | list[float]) -> float:
    """Compute effective frame rate (Hz) from monotonic timestamps."""
    ts = np.asarray(timestamps_s, dtype=np.float64)
    if len(ts) < 2:
        return 0.0
    span = float(ts[-1] - ts[0])
    return float((len(ts) - 1) / span) if span > 1e-9 else 0.0


def compute_latency_stats(latencies_ms: np.ndarray | list[float]) -> dict[str, float]:
    """Compute mean, median (p50), p95, and max latency in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if len(arr) == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(np.max(arr)),
    }


def compute_tracking_success_rate(detected_flags: np.ndarray | list[bool | int]) -> float:
    """Percentage [0, 100] of frames where a face was successfully tracked."""
    arr = np.asarray(detected_flags, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    return float(np.mean(arr > 0.5) * 100.0)


def compute_normalized_landmark_error(
    pred_landmarks: np.ndarray,
    gt_landmarks: np.ndarray,
    inter_ocular_dist: float | None = None,
) -> float:
    """Compute Normalized Mean Error (NME) between predicted and reference 2D/3D landmarks."""
    pred = np.asarray(pred_landmarks, dtype=np.float64)
    gt = np.asarray(gt_landmarks, dtype=np.float64)
    if pred.shape != gt.shape or len(pred) == 0:
        raise ValueError("Predicted and ground-truth landmarks must have identical non-empty shape.")
    dists = np.linalg.norm(pred - gt, axis=-1)
    if inter_ocular_dist is None:
        # Normalize by bounding box diagonal of ground-truth landmarks
        span = np.max(gt, axis=0) - np.min(gt, axis=0)
        norm = float(np.linalg.norm(span[:2]))
    else:
        norm = float(inter_ocular_dist)
    norm = max(norm, 1e-6)
    return float(np.mean(dists) / norm)


def compute_head_pose_angular_error(
    pred_euler_deg: tuple[float, float, float] | np.ndarray,
    gt_euler_deg: tuple[float, float, float] | np.ndarray,
) -> dict[str, float]:
    """Compute per-axis absolute error and geodesic SO(3) angular error in degrees."""
    py, pp, pr = [float(x) for x in pred_euler_deg]
    gy, gp, gr = [float(x) for x in gt_euler_deg]
    q_pred = euler_deg_to_quaternion(py, pp, pr)
    q_gt = euler_deg_to_quaternion(gy, gp, gr)
    return {
        "yaw_err_deg": abs(py - gy),
        "pitch_err_deg": abs(pp - gp),
        "roll_err_deg": abs(pr - gr),
        "geodesic_err_deg": quaternion_angle_deg(q_pred, q_gt),
    }


def compute_jitter(signal: np.ndarray | list[float]) -> dict[str, float]:
    """Quantify high-frequency jitter via std, RMS first-difference velocity, and RMS second-difference accel."""
    arr = np.asarray(signal, dtype=np.float64)
    if len(arr) < 3:
        return {"std": 0.0, "rms_vel": 0.0, "rms_accel": 0.0}
    d1 = np.diff(arr, axis=0)
    d2 = np.diff(arr, n=2, axis=0)
    return {
        "std": float(np.std(arr)),
        "rms_vel": float(np.sqrt(np.mean(d1 ** 2))),
        "rms_accel": float(np.sqrt(np.mean(d2 ** 2))),
    }


def estimate_step_lag_samples(
    signal: np.ndarray | list[float],
    step_idx: int,
    target_val: float,
    threshold_ratio: float = 0.8,
) -> int:
    """Measure number of samples after a step transition until signal reaches threshold_ratio of target."""
    arr = np.asarray(signal, dtype=np.float64)
    if step_idx >= len(arr):
        return 0
    base = float(np.mean(arr[max(0, step_idx - 5) : step_idx])) if step_idx > 0 else 0.0
    threshold = base + threshold_ratio * (target_val - base)
    for i in range(step_idx, len(arr)):
        if (target_val >= base and arr[i] >= threshold) or (target_val < base and arr[i] <= threshold):
            return i - step_idx
    return len(arr) - step_idx


def compute_expression_activation_accuracy(
    predicted_scores: np.ndarray | list[float],
    ground_truth_active: np.ndarray | list[bool | int],
    threshold: float = 0.25,
) -> dict[str, float]:
    """Evaluate binary expression activation accuracy, precision, recall, and F1."""
    pred = np.asarray(predicted_scores, dtype=np.float64) >= threshold
    gt = np.asarray(ground_truth_active, dtype=bool)
    if len(pred) == 0 or len(pred) != len(gt):
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = int(np.sum(pred & gt))
    tn = int(np.sum((~pred) & (~gt)))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))

    acc = (tp + tn) / len(gt)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": float(acc * 100.0),
        "precision": float(prec * 100.0),
        "recall": float(rec * 100.0),
        "f1": float(f1 * 100.0),
    }
