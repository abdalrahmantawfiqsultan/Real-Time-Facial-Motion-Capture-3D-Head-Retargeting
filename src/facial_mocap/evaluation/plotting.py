"""Matplotlib visualization generators for experimental CSV results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style_ax(ax) -> None:
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_smoothing_comparison(
    traces: dict[str, np.ndarray],
    timestamps: np.ndarray,
    gt_signal: np.ndarray,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot time-domain smoothing trajectories plus jitter/lag bar comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    ax = axes[0]
    ax.plot(timestamps, gt_signal, label="Reference Signal", color="#111827", linewidth=2.0, linestyle="--")
    palette = {"none": "#ef4444", "ema": "#3b82f6", "one_euro": "#10b981"}
    labels = {"none": "No Smoothing", "ema": "EMA (alpha=0.35)", "one_euro": "One Euro Filter"}
    for key, sig in traces.items():
        ax.plot(timestamps, sig, label=labels.get(key, key), color=palette.get(key), linewidth=1.6, alpha=0.9)
    ax.set_title("Experiment 4: Temporal Filter Trajectory (Hold + Step + Motion)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Expression / Pose Value")
    ax.legend(loc="upper left", fontsize=8.5)
    _style_ax(ax)

    ax2 = axes[1]
    x = np.arange(len(summary_df))
    w = 0.35
    ax2.bar(x - w / 2, summary_df["static_jitter_rms_accel"], width=w, label="Static Jitter (RMS Accel)", color="#6366f1")
    ax2.bar(x + w / 2, summary_df["dynamic_rmse"], width=w, label="Dynamic Tracking RMSE", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([labels.get(a, a) for a in summary_df["algorithm"]], fontsize=8.5)
    ax2.set_title("Jitter Suppression vs. Dynamic Tracking Error")
    ax2.set_ylabel("Error / Jitter Magnitude")
    ax2.legend(fontsize=8.5)
    _style_ax(ax2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_realtime_performance(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Experiment 5 FPS, end-to-end latency, and CPU/RAM across resolutions."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    res_labels = df["resolution"].tolist()
    x = np.arange(len(res_labels))

    ax = axes[0]
    w = 0.32
    ax.bar(x - w / 2, df["webcam_fps"], width=w, label="Webcam FPS", color="#3b82f6")
    ax.bar(x + w / 2, df["tracking_fps"], width=w, label="Tracking+Retarget FPS", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(res_labels)
    ax.set_title("Experiment 5: Throughput (FPS)")
    ax.set_ylabel("Frames / Second")
    ax.legend(fontsize=8)
    _style_ax(ax)

    ax = axes[1]
    ax.bar(x - w / 2, df["mean_latency_ms"], width=w, label="Mean Latency (ms)", color="#f59e0b")
    ax.bar(x + w / 2, df["p95_latency_ms"], width=w, label="P95 Latency (ms)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(res_labels)
    ax.set_title("End-to-End Pipeline Latency")
    ax.set_ylabel("Milliseconds (ms)")
    ax.legend(fontsize=8)
    _style_ax(ax)

    ax = axes[2]
    ax.bar(x - w / 2, df["cpu_pct"], width=w, label="CPU (%)", color="#8b5cf6")
    ax2 = ax.twinx()
    ax2.plot(x + w / 2, df["ram_mb"], marker="o", color="#ec4899", linewidth=2, label="RAM (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(res_labels)
    ax.set_title("Resource Utilization")
    ax.set_ylabel("CPU Utilization (%)")
    ax2.set_ylabel("RAM (MB)")
    _style_ax(ax)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_retargeting_verification(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Experiment 2 vertex displacement across top MetaHuman ARKit morph targets."""
    top = df.sort_values("max_vertex_disp", ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=150)
    y = np.arange(len(top))
    ax.barh(y, top["max_vertex_disp"], color="#3b82f6")
    ax.set_yticks(y)
    ax.set_yticklabels(top["blendshape"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Max Normalized Vertex Displacement (world units at weight = 1.0)")
    ax.set_title("Experiment 2: MetaHuman FBX Blendshape Retargeting Displacement (Top 18 Shapes)")
    _style_ax(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_head_pose_verification(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Experiment 3 head pose estimation round-trip & clamping verification."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    for axis_name, col in [("Yaw", "#3b82f6"), ("Pitch", "#10b981"), ("Roll", "#f59e0b")]:
        sub = df[df["sweep_axis"] == axis_name.lower()]
        axes[0].plot(sub["target_deg"], sub["estimated_deg"], marker="o", markersize=4, label=axis_name, color=col)
    axes[0].set_title("Experiment 3: Head Pose Coordinate & Limit Sweep")
    axes[0].set_xlabel("Input Angle (deg)")
    axes[0].set_ylabel("Retargeted Output Angle (deg)")
    axes[0].legend()
    _style_ax(axes[0])

    axes[1].bar(df["sweep_axis"].unique(), [df[df["sweep_axis"] == a]["geodesic_err_deg"].mean() for a in df["sweep_axis"].unique()], color=["#3b82f6", "#10b981", "#f59e0b"])
    axes[1].set_title("Unclamped In-Range Geodesic Round-Trip Error")
    axes[1].set_ylabel("Mean Error (deg)")
    _style_ax(axes[1])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison(df: pd.DataFrame, out_path: Path) -> Path:
    """Plot Experiment 7 comparison across FBX, GLB, and OBJ models."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=150)
    x = np.arange(len(df))
    axes[0].bar(x, df["load_time_ms"], color=["#3b82f6", "#10b981", "#f59e0b"][: len(df)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model_name"], fontsize=8.5)
    axes[0].set_title("Experiment 7: Model Load Time (ms)")
    axes[0].set_ylabel("Milliseconds (ms)")
    _style_ax(axes[0])

    axes[1].bar(x, df["unique_morph_targets"], color=["#6366f1", "#14b8a6", "#ef4444"][: len(df)])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["model_name"], fontsize=8.5)
    axes[1].set_title("Supported Unique Morph Targets")
    axes[1].set_ylabel("Target Count")
    _style_ax(axes[1])

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
