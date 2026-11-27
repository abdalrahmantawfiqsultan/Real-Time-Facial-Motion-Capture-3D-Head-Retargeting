"""Phase 2 deliverable: minimal standalone webcam preview with OpenCV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facial_mocap.core.camera import WebcamCapture, select_best_camera_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone webcam preview prototype")
    parser.add_argument("--camera", type=int, default=-1, help="Camera index (-1 auto-selects live camera)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=0, help="Optional max frames for automated check")
    args = parser.parse_args()

    cam_idx = select_best_camera_index(0, True) if args.camera < 0 else args.camera
    cam = WebcamCapture(cam_idx, args.width, args.height, fps=30, mirror=True)
    if not cam.open():
        print("Failed to open webcam.", file=sys.stderr)
        return 1

    count = 0
    try:
        while True:
            pkt = cam.read_frame()
            if pkt is None:
                continue
            count += 1
            if args.frames > 0 and count >= args.frames:
                break
            cv2.imshow("Prototype: Webcam Preview (ESC to quit)", pkt.bgr_frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
    print(f"Captured {count} frames.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
