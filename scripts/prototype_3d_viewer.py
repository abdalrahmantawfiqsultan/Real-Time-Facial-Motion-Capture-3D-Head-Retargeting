"""Phase 5 deliverable: standalone 3D head viewer exercising morph targets and head rotation."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from facial_mocap.core.geometry import euler_deg_to_quaternion
from facial_mocap.model import ModelLoader
from facial_mocap.rendering import OpenGLHeadWidget


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone 3D head viewer prototype")
    parser.add_argument("--model", type=str, default=str(ROOT / "metaHumanHead_52shapekeys_01.fbx"))
    parser.add_argument("--duration", type=float, default=0.0, help="Auto-close after N seconds")
    args = parser.parse_args()

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    asset = ModelLoader.load(args.model)
    widget = OpenGLHeadWidget(target_fps=60)
    widget.setWindowTitle(f"3D Head Prototype - {Path(args.model).name}")
    widget.resize(720, 640)
    widget.load_asset(asset)
    widget.show()

    t0 = time.perf_counter()

    def animate() -> None:
        t = time.perf_counter() - t0
        jaw = 0.5 * (1.0 + math.sin(t * 2.5)) * 0.75
        smile = 0.5 * (1.0 + math.sin(t * 1.7 + 1.0)) * 0.8
        blink = max(0.0, math.sin(t * 3.1)) ** 12
        q = euler_deg_to_quaternion(
            yaw=20.0 * math.sin(t * 1.1),
            pitch=10.0 * math.sin(t * 0.8),
            roll=6.0 * math.sin(t * 0.6),
        )
        widget.update_animation(
            {
                "jawOpen": jaw,
                "mouthSmileLeft": smile,
                "mouthSmileRight": smile,
                "eyeBlinkLeft": blink,
                "eyeBlinkRight": blink,
            },
            q,
        )

    anim_timer = QTimer()
    anim_timer.timeout.connect(animate)
    anim_timer.start(16)

    if args.duration > 0:
        QTimer.singleShot(int(args.duration * 1000), widget.close)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
