"""Phase 3 deliverable: standalone webcam + MediaPipe FaceLandmarker + blendshapes prototype."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facial_mocap.core.camera import WebcamCapture, select_best_camera_index
from facial_mocap.core.preprocessing import ImagePreprocessor
from facial_mocap.core.tracker import FaceTracker, draw_tracking_overlay


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone facial tracking prototype")
    parser.add_argument("--frames", type=int, default=0, help="Optional max frames for automated check")
    args = parser.parse_args()

    cam = WebcamCapture(select_best_camera_index(0, True), 640, 480, 30, mirror=True)
    if not cam.open():
        print("Failed to open webcam.", file=sys.stderr)
        return 1

    prep = ImagePreprocessor()
    tracker = FaceTracker(ROOT / "assets" / "models" / "face_landmarker.task")
    count = 0
    detected = 0
    try:
        while True:
            pkt = cam.read_frame()
            if pkt is None:
                continue
            count += 1
            rgb = prep.process(pkt.bgr_frame)
            res = tracker.process(rgb, pkt.frame_id, pkt.capture_ts, pkt.mirrored)
            if res.face_detected:
                detected += 1
            if args.frames > 0:
                if count >= args.frames:
                    break
                continue
            vis = draw_tracking_overlay(pkt.bgr_frame, res)
            cv2.imshow("Prototype: MediaPipe Face Tracking (ESC to quit)", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        tracker.close()
        cam.release()
        cv2.destroyAllWindows()
    print(f"Processed {count} frames, face detected in {detected} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
