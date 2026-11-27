"""Evaluation metrics, session recording, experiment runners, and plotting."""

from facial_mocap.evaluation.experiments import run_all_automated_experiments
from facial_mocap.evaluation.metrics import (
    compute_expression_activation_accuracy,
    compute_fps,
    compute_head_pose_angular_error,
    compute_jitter,
    compute_latency_stats,
    compute_normalized_landmark_error,
    compute_tracking_success_rate,
)
from facial_mocap.evaluation.recorder import SessionRecorder

__all__ = [
    "SessionRecorder",
    "compute_expression_activation_accuracy",
    "compute_fps",
    "compute_head_pose_angular_error",
    "compute_jitter",
    "compute_latency_stats",
    "compute_normalized_landmark_error",
    "compute_tracking_success_rate",
    "run_all_automated_experiments",
]
