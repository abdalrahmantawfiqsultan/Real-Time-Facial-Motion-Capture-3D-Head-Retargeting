"""CLI runner for automated benchmarks and interactive live-webcam experimental sessions."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facial_mocap.config import load_config
from facial_mocap.core.camera import WebcamCapture, select_best_camera_index
from facial_mocap.core.monitor import PerformanceMonitor
from facial_mocap.core.preprocessing import ImagePreprocessor
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.tracker import FaceTracker, draw_tracking_overlay
from facial_mocap.evaluation.experiments import run_all_automated_experiments
from facial_mocap.evaluation.recorder import SessionRecorder
from facial_mocap.logging_utils import setup_logging


def run_live_session(label: str, duration_sec: float, enhance_lighting: bool) -> int:
    """Record a labeled live webcam session for Exp 1, 2, 3, or 6."""
    cfg = load_config()
    cam_idx = select_best_camera_index(cfg.camera.device_index, cfg.camera.auto_select_live)
    cam = WebcamCapture(cam_idx, cfg.camera.width, cfg.camera.height, cfg.camera.fps, cfg.camera.mirror)
    if not cam.open():
        print("Failed to open webcam.", file=sys.stderr)
        return 1

    prep = ImagePreprocessor(enhance_lighting=enhance_lighting)
    tracker = FaceTracker(cfg.resolve_path(cfg.tracking.mediapipe_model_path))
    retargeter = FacialRetargeter(cfg.retargeting)
    mon = PerformanceMonitor()
    rec = SessionRecorder()
    out_dir = rec.start(label=label, metadata={"duration_sec": duration_sec, "enhance_lighting": enhance_lighting})

    t0 = time.perf_counter()
    try:
        while time.perf_counter() - t0 < duration_sec:
            pkt = cam.read_frame()
            if pkt is None:
                continue
            mon.record_webcam_frame(pkt.capture_ts)
            rgb = prep.process(pkt.bgr_frame)
            res = tracker.process(rgb, pkt.frame_id, pkt.capture_ts, pkt.mirrored)
            mon.record_tracking_frame(res.face_detected, res.tracking_ts)
            pose = retargeter.process(res)
            mon.record_render_frame(pkt.capture_ts, 0)
            rec.record_frame(pose, mon.snapshot())

            vis = draw_tracking_overlay(pkt.bgr_frame, res)
            cv2.imshow(f"Recording '{label}' (ESC to stop)", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        rec.stop()
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()

    print(f"Saved {rec.frame_count} frames to {out_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Facial Mocap Experiment Runner")
    parser.add_argument("--automated", action="store_true", help="Run automated Experiments 2, 3, 4, 5, and 7")
    parser.add_argument("--live-session", type=str, default=None, help="Record a labeled live session (e.g. smiling, low_light)")
    parser.add_argument("--duration", type=float, default=10.0, help="Live session duration in seconds")
    parser.add_argument("--clahe", action="store_true", help="Enable CLAHE lighting enhancement for live session")
    args = parser.parse_args()

    setup_logging()
    if args.live_session:
        return run_live_session(args.live_session, args.duration, args.clahe)

    results = run_all_automated_experiments()
    for name, df in results.items():
        print(f"\n=== {name.upper()} ===")
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
