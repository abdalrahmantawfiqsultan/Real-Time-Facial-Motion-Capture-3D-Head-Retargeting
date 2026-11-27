"""Session telemetry recorder for custom webcam dataset & experimental CSV capture."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

from facial_mocap.config import PROJECT_ROOT
from facial_mocap.core.types import PerformanceSnapshot, RetargetedPose

logger = logging.getLogger(__name__)

TRACKED_TELEMETRY_SHAPES = [
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "browInnerUp",
    "browDownLeft",
    "browDownRight",
    "mouthPucker",
    "cheekPuff",
]


class SessionRecorder:
    """Records per-frame retargeted pose, raw expressions, and system telemetry to CSV."""

    def __init__(self, output_root: Path | None = None) -> None:
        self.output_root = output_root or (PROJECT_ROOT / "experiments" / "datasets" / "custom_webcam")
        self._file = None
        self._writer: csv.writer | None = None
        self._active = False
        self._session_dir: Path | None = None
        self._label: str = "neutral"
        self._start_ts: float = 0.0
        self._frame_count: int = 0

    @property
    def is_recording(self) -> bool:
        return self._active

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def session_dir(self) -> Path | None:
        return self._session_dir

    def start(self, label: str = "neutral", metadata: dict | None = None) -> Path:
        self.stop()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        safe_label = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in label)
        self._session_dir = self.output_root / f"{stamp}_{safe_label}"
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._label = label
        self._start_ts = time.perf_counter()
        self._frame_count = 0

        if metadata:
            (self._session_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )

        csv_path = self._session_dir / "telemetry.csv"
        self._file = csv_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        header = [
            "frame_id",
            "elapsed_s",
            "label",
            "face_detected",
            "raw_yaw_deg",
            "raw_pitch_deg",
            "raw_roll_deg",
            "smooth_yaw_deg",
            "smooth_pitch_deg",
            "smooth_roll_deg",
            "webcam_fps",
            "tracking_fps",
            "render_fps",
            "latency_ms",
            "cpu_pct",
            "gpu_pct",
            "ram_mb",
        ]
        for s in TRACKED_TELEMETRY_SHAPES:
            header.append(f"raw_{s}")
            header.append(f"smooth_{s}")
        self._writer.writerow(header)
        self._active = True
        logger.info("Started session recording at %s", self._session_dir)
        return self._session_dir

    def record_frame(self, pose: RetargetedPose, perf: PerformanceSnapshot) -> None:
        if not self._active or self._writer is None:
            return
        elapsed = pose.processed_ts - self._start_ts
        ry, rp, rr = pose.raw_euler_deg
        sy, sp, sr = pose.head_euler_deg
        row = [
            pose.frame_id,
            f"{elapsed:.4f}",
            self._label,
            int(pose.face_detected),
            f"{ry:.3f}",
            f"{rp:.3f}",
            f"{rr:.3f}",
            f"{sy:.3f}",
            f"{sp:.3f}",
            f"{sr:.3f}",
            f"{perf.webcam_fps:.2f}",
            f"{perf.tracking_fps:.2f}",
            f"{perf.render_fps:.2f}",
            f"{perf.latency_ms:.2f}",
            f"{perf.cpu_pct:.1f}",
            f"{perf.gpu_pct:.1f}" if perf.gpu_pct is not None else "",
            f"{perf.ram_mb:.1f}",
        ]
        for s in TRACKED_TELEMETRY_SHAPES:
            row.append(f"{pose.raw_blendshapes.get(s, 0.0):.4f}")
            row.append(f"{pose.morph_weights.get(s, 0.0):.4f}")
        self._writer.writerow(row)
        self._frame_count += 1

    def stop(self) -> Path | None:
        out_dir = self._session_dir
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception:
                pass
            self._file = None
        self._writer = None
        if self._active:
            logger.info("Stopped session recording (%d frames) -> %s", self._frame_count, out_dir)
        self._active = False
        return out_dir
