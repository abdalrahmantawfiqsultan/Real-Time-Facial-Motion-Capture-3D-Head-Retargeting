"""Application entry point for Real-Time Facial Motion Capture and 3D Head Retargeting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from facial_mocap.config import load_config
from facial_mocap.gui import MainWindow
from facial_mocap.logging_utils import setup_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real-Time Facial Motion Capture & 3D Head Retargeting")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--model", type=str, default=None, help="Override initial 3D head model path")
    parser.add_argument("--autostart", action="store_true", help="Automatically start webcam tracking on launch")
    parser.add_argument(
        "--smoke-test",
        type=float,
        default=0.0,
        help="Run automated GUI + tracking smoke test for N seconds and exit cleanly",
    )
    args = parser.parse_args(argv)

    setup_logging()
    cfg = load_config(args.config)
    if args.model:
        cfg.model.default_model_path = args.model

    # Configure OpenGL 3.3 Core Profile before QApplication creation
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv)
    window = MainWindow(cfg)
    window.show()

    if args.autostart or args.smoke_test > 0:
        QTimer.singleShot(150, window.start_tracking)

    if args.smoke_test > 0:
        QTimer.singleShot(int(args.smoke_test * 1000), window.close)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
