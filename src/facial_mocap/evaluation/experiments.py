"""Automated scientific experiment runners producing real CSV tables and plots."""

from __future__ import annotations

import json
import logging
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from facial_mocap.config import PROJECT_ROOT, load_config
from facial_mocap.core.camera import WebcamCapture, select_best_camera_index
from facial_mocap.core.geometry import (
    apply_rotation_controls,
    euler_deg_to_quaternion,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_euler_deg,
)
from facial_mocap.core.monitor import PerformanceMonitor
from facial_mocap.core.preprocessing import ImagePreprocessor
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.smoothing import EMAFilter, NoOpFilter, OneEuroFilter, QuaternionSlerpFilter
from facial_mocap.core.tracker import FaceTracker
from facial_mocap.evaluation.metrics import (
    compute_fps,
    compute_head_pose_angular_error,
    compute_jitter,
    compute_latency_stats,
    compute_tracking_success_rate,
    estimate_step_lag_samples,
)
from facial_mocap.evaluation.plotting import (
    plot_head_pose_verification,
    plot_model_comparison,
    plot_realtime_performance,
    plot_retargeting_verification,
    plot_smoothing_comparison,
)
from facial_mocap.model import ModelLoader, MorphTargetAnimator

logger = logging.getLogger(__name__)


def run_experiment_4_smoothing(results_dir: Path, plots_dir: Path) -> pd.DataFrame:
    """Experiment 4: Compare None vs EMA vs One Euro Filter on controlled ground-truth + noise."""
    rng = np.random.default_rng(42)
    dt = 1.0 / 30.0
    n = 240
    t = np.arange(n) * dt

    # Reference trajectory: static hold [0..2s], step to 0.9 [2..4s], 1.2 Hz motion [4..8s]
    gt = np.zeros(n, dtype=np.float64)
    gt[60:120] = 0.9
    gt[120:] = 0.45 + 0.45 * np.sin(2.0 * np.pi * 1.2 * (t[120:] - t[120]))
    noisy = np.clip(gt + rng.normal(0.0, 0.035, size=n), 0.0, 1.0)

    filters = {
        "none": NoOpFilter(),
        "ema": EMAFilter(alpha=0.35),
        "one_euro": OneEuroFilter(min_cutoff=1.0, beta=0.8, d_cutoff=1.0),
    }

    traces: dict[str, np.ndarray] = {}
    rows = []
    for name, flt in filters.items():
        out = np.array([flt.filter(float(val), float(ts)) for val, ts in zip(noisy, t)], dtype=np.float64)
        traces[name] = out

        hold_jit = compute_jitter(out[5:55])
        step_lag_samples = estimate_step_lag_samples(out, 60, 0.9, threshold_ratio=0.8)
        dyn_rmse = float(np.sqrt(np.mean((out[120:] - gt[120:]) ** 2)))
        overall_rmse = float(np.sqrt(np.mean((out - gt) ** 2)))

        # Quaternion SLERP evaluation over noisy static + step rotation
        q_flt = QuaternionSlerpFilter(mode=name, alpha=0.35, min_cutoff=1.0, beta=0.8)
        q_errs = []
        for idx in range(60):
            noisy_yaw = float(rng.normal(0.0, 1.8))
            q_in = euler_deg_to_quaternion(noisy_yaw, 0.0, 0.0)
            q_out = q_flt.filter(q_in, float(t[idx]))
            ey, _, _ = rotation_matrix_to_euler_deg(quaternion_to_rotation_matrix(q_out))
            q_errs.append(ey)
        rot_jit = compute_jitter(q_errs[5:])

        rows.append(
            {
                "algorithm": name,
                "static_std": hold_jit["std"],
                "static_jitter_rms_vel": hold_jit["rms_vel"],
                "static_jitter_rms_accel": hold_jit["rms_accel"],
                "step_lag_samples": step_lag_samples,
                "step_lag_ms": step_lag_samples * dt * 1000.0,
                "dynamic_rmse": dyn_rmse,
                "overall_rmse": overall_rmse,
                "rot_static_std_deg": rot_jit["std"],
            }
        )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp4_smoothing_comparison.csv"
    df.to_csv(csv_path, index=False)
    plot_smoothing_comparison(traces, t, gt, df, plots_dir / "exp4_smoothing_comparison.png")
    logger.info("Saved Experiment 4 results -> %s", csv_path)
    return df


def run_experiment_5_realtime(
    results_dir: Path,
    plots_dir: Path,
    duration_sec: float = 4.0,
) -> pd.DataFrame:
    """Experiment 5: Measure real-time webcam + MediaPipe + retargeting + morph animation at 640x480 and 1280x720."""
    cfg = load_config()
    asset = ModelLoader.load(cfg.resolve_path(cfg.model.default_model_path))
    animator = MorphTargetAnimator(asset)
    retargeter = FacialRetargeter(cfg.retargeting)
    retargeter.set_available_targets(asset.unique_morph_target_names)
    prep = ImagePreprocessor()
    tracker = FaceTracker(cfg.resolve_path(cfg.tracking.mediapipe_model_path))
    mon = PerformanceMonitor()
    proc = psutil.Process()

    cam_idx = select_best_camera_index(cfg.camera.device_index, cfg.camera.auto_select_live)
    rows = []
    try:
        for w, h in [(640, 480), (1280, 720)]:
            cam = WebcamCapture(cam_idx, w, h, 30, mirror=True)
            if not cam.open():
                logger.warning("Skipping %dx%d in Exp 5: camera failed to open", w, h)
                continue

            retargeter.smoother.reset()
            latencies_ms: list[float] = []
            cam_stamps: list[float] = []
            trk_stamps: list[float] = []
            morph_times_ms: list[float] = []
            detected_flags: list[int] = []
            cpu_samples: list[float] = []
            ram_samples: list[float] = []

            proc.cpu_percent(interval=None)
            t_start = time.perf_counter()
            while time.perf_counter() - t_start < duration_sec:
                pkt = cam.read_frame()
                if pkt is None:
                    continue
                cam_stamps.append(pkt.capture_ts)
                rgb = prep.process(pkt.bgr_frame)
                res = tracker.process(rgb, pkt.frame_id, pkt.capture_ts, pkt.mirrored)
                pose = retargeter.process(res)
                morph_ms = animator.apply_pose(pose.morph_weights, pose.head_quaternion)
                end_ts = time.perf_counter()

                trk_stamps.append(end_ts)
                latencies_ms.append((end_ts - pkt.capture_ts) * 1000.0)
                morph_times_ms.append(morph_ms)
                detected_flags.append(int(res.face_detected))
                if len(trk_stamps) % 10 == 0:
                    cpu_samples.append(psutil.cpu_percent(interval=None))
                    ram_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))

            cam.release()
            lat = compute_latency_stats(latencies_ms)
            snap = mon.snapshot()
            rows.append(
                {
                    "resolution": f"{w}x{h}",
                    "frames": len(trk_stamps),
                    "webcam_fps": compute_fps(cam_stamps),
                    "tracking_fps": compute_fps(trk_stamps),
                    "tracking_success_pct": compute_tracking_success_rate(detected_flags),
                    "mean_latency_ms": lat["mean_ms"],
                    "p50_latency_ms": lat["p50_ms"],
                    "p95_latency_ms": lat["p95_ms"],
                    "max_latency_ms": lat["max_ms"],
                    "mean_morph_eval_ms": float(np.mean(morph_times_ms)) if morph_times_ms else 0.0,
                    "cpu_pct": float(np.mean(cpu_samples)) if cpu_samples else snap.cpu_pct,
                    "gpu_pct": snap.gpu_pct if snap.gpu_pct is not None else np.nan,
                    "ram_mb": float(np.mean(ram_samples)) if ram_samples else snap.ram_mb,
                }
            )
    finally:
        tracker.close()

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp5_realtime_performance.csv"
    df.to_csv(csv_path, index=False)
    if not df.empty:
        plot_realtime_performance(df, plots_dir / "exp5_realtime_performance.png")
    logger.info("Saved Experiment 5 results -> %s", csv_path)
    return df


def run_experiment_2_retargeting(results_dir: Path, plots_dir: Path) -> pd.DataFrame:
    """Experiment 2: Verify all 51 morph target mappings and deformation displacements on MetaHuman FBX."""
    cfg = load_config()
    asset = ModelLoader.load(cfg.resolve_path(cfg.model.default_model_path))
    retargeter = FacialRetargeter(cfg.retargeting)
    retargeter.set_available_targets(asset.unique_morph_target_names)
    animator = MorphTargetAnimator(asset)

    rows = []
    for name in asset.unique_morph_target_names:
        mapped = retargeter.map_expressions({name: 1.0})
        eval_ms = animator.apply_pose(mapped)
        disps = [
            float(np.linalg.norm(st.vertices - st.mesh.base_vertices, axis=1).max())
            for st in animator.states
            if name in st.mesh.morph_target_names
        ]
        affected_meshes = [
            st.mesh.name for st in animator.states if name in st.mesh.morph_target_names
        ]
        rows.append(
            {
                "blendshape": name,
                "mapped_weight": mapped.get(name, 0.0),
                "affected_mesh_count": len(affected_meshes),
                "affected_meshes": ";".join(affected_meshes),
                "max_vertex_disp": max(disps) if disps else 0.0,
                "eval_ms": eval_ms,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp2_retargeting_verification.csv"
    df.to_csv(csv_path, index=False)
    plot_retargeting_verification(df, plots_dir / "exp2_retargeting_verification.png")
    logger.info("Saved Experiment 2 results -> %s", csv_path)
    return df


def run_experiment_3_head_pose(results_dir: Path, plots_dir: Path) -> pd.DataFrame:
    """Experiment 3: Verify Euler <-> Quaternion round-trip and rotation limit clamping across Yaw/Pitch/Roll."""
    rows = []
    sweeps = {
        "yaw": (np.linspace(-60, 60, 25), (65.0, 50.0, 45.0)),
        "pitch": (np.linspace(-45, 45, 19), (65.0, 50.0, 45.0)),
        "roll": (np.linspace(-40, 40, 17), (65.0, 50.0, 45.0)),
    }
    for axis_name, (angles, limits) in sweeps.items():
        for ang in angles:
            inp = (
                float(ang) if axis_name == "yaw" else 0.0,
                float(ang) if axis_name == "pitch" else 0.0,
                float(ang) if axis_name == "roll" else 0.0,
            )
            q_ctrl, clamped = apply_rotation_controls(
                inp, max_yaw_deg=limits[0], max_pitch_deg=limits[1], max_roll_deg=limits[2]
            )
            est = rotation_matrix_to_euler_deg(quaternion_to_rotation_matrix(q_ctrl))
            err = compute_head_pose_angular_error(est, clamped)
            idx = {"yaw": 0, "pitch": 1, "roll": 2}[axis_name]
            rows.append(
                {
                    "sweep_axis": axis_name,
                    "target_deg": float(ang),
                    "estimated_deg": float(est[idx]),
                    "geodesic_err_deg": err["geodesic_err_deg"],
                }
            )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp3_head_pose_verification.csv"
    df.to_csv(csv_path, index=False)
    plot_head_pose_verification(df, plots_dir / "exp3_head_pose_verification.png")
    logger.info("Saved Experiment 3 results -> %s", csv_path)
    return df


def _create_reference_glb_and_obj(tmp_dir: Path) -> tuple[Path, Path]:
    """Generate minimal valid reference GLB (with 3 morph targets) and OBJ (static) for Exp 7."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    obj_path = tmp_dir / "reference_static_head.obj"
    obj_path.write_text(
        "# Minimal reference static tetrahedron head\n"
        "v 0.0 1.0 0.0\n"
        "v -0.8 -0.6 0.6\n"
        "v 0.8 -0.6 0.6\n"
        "v 0.0 -0.6 -0.8\n"
        "f 1 2 3\n"
        "f 1 3 4\n"
        "f 1 4 2\n"
        "f 2 4 3\n",
        encoding="utf-8",
    )

    glb_path = tmp_dir / "reference_morph_head.glb"
    verts = np.array(
        [[0.0, 1.0, 0.0], [-0.8, -0.6, 0.6], [0.8, -0.6, 0.6], [0.0, -0.6, -0.8]],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2], dtype=np.uint16)
    dv_jaw = np.array([[0, 0, 0], [0, -0.2, 0], [0, -0.2, 0], [0, 0, 0]], dtype=np.float32)
    dv_smile_l = np.array([[0, 0, 0], [-0.1, 0.15, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    dv_smile_r = np.array([[0, 0, 0], [0, 0, 0], [0.1, 0.15, 0], [0, 0, 0]], dtype=np.float32)

    bin_data = verts.tobytes() + dv_jaw.tobytes() + dv_smile_l.tobytes() + dv_smile_r.tobytes() + indices.tobytes()
    while len(bin_data) % 4 != 0:
        bin_data += b"\x00"

    gltf_json = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "RefMorphHead"}],
        "meshes": [
            {
                "name": "RefMorphHead",
                "extras": {"targetNames": ["jawOpen", "mouthSmileLeft", "mouthSmileRight"]},
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "indices": 4,
                        "targets": [{"POSITION": 1}, {"POSITION": 2}, {"POSITION": 3}],
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 48},
            {"buffer": 0, "byteOffset": 144, "byteLength": 48},
            {"buffer": 0, "byteOffset": 192, "byteLength": 24},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 3, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 4, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf_json).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_data), 0x004E4942)
        + bin_data
    )
    glb_path.write_bytes(glb)
    return glb_path, obj_path


def run_experiment_7_models(results_dir: Path, plots_dir: Path) -> pd.DataFrame:
    """Experiment 7: Compare loading speed, mesh stats, and morph compatibility across FBX, GLB, and OBJ."""
    cfg = load_config()
    fbx_path = cfg.resolve_path(cfg.model.default_model_path)
    glb_path, obj_path = _create_reference_glb_and_obj(PROJECT_ROOT / "assets" / "models" / "samples")

    rows = []
    for path in [fbx_path, glb_path, obj_path]:
        asset = ModelLoader.load(path)
        rep = asset.report
        rows.append(
            {
                "model_name": path.name,
                "format": rep.file_format.upper(),
                "file_size_bytes": rep.file_size_bytes,
                "load_time_ms": rep.load_time_ms,
                "meshes": rep.mesh_count,
                "vertices": rep.total_vertices,
                "triangles": rep.total_triangles,
                "unique_morph_targets": len(rep.unique_morph_targets),
                "supports_morph_targets": rep.supports_morph_targets,
                "supports_head_rotation": rep.supports_head_rotation,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "exp7_model_comparison.csv"
    df.to_csv(csv_path, index=False)
    plot_model_comparison(df, plots_dir / "exp7_model_comparison.png")
    logger.info("Saved Experiment 7 results -> %s", csv_path)
    return df


def run_all_automated_experiments() -> dict[str, pd.DataFrame]:
    """Run all automated experiments (Exp 2, 3, 4, 5, 7) and export CSVs + PNG plots."""
    results_dir = PROJECT_ROOT / "experiments" / "results"
    plots_dir = PROJECT_ROOT / "experiments" / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    return {
        "exp2": run_experiment_2_retargeting(results_dir, plots_dir),
        "exp3": run_experiment_3_head_pose(results_dir, plots_dir),
        "exp4": run_experiment_4_smoothing(results_dir, plots_dir),
        "exp5": run_experiment_5_realtime(results_dir, plots_dir, duration_sec=4.0),
        "exp7": run_experiment_7_models(results_dir, plots_dir),
    }
