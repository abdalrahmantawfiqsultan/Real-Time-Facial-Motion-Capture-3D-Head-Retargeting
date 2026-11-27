"""Phase 1 environment verification script for Real-Time Facial Mocap."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    print("=== Environment Verification ===")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    failures = []

    required = [
        ("cv2", "OpenCV"),
        ("mediapipe", "MediaPipe"),
        ("numpy", "NumPy"),
        ("scipy", "SciPy"),
        ("PySide6", "PySide6"),
        ("OpenGL", "PyOpenGL"),
        ("matplotlib", "Matplotlib"),
        ("pandas", "Pandas"),
        ("psutil", "psutil"),
        ("PIL", "Pillow"),
        ("pytest", "pytest"),
    ]
    for mod, label in required:
        try:
            m = __import__(mod)
            print(f"  [OK] {label}: {getattr(m, '__version__', 'installed')}")
        except Exception as exc:
            print(f"  [FAIL] {label}: {exc}")
            failures.append(label)

    # Check MediaPipe task file
    task_file = ROOT / "assets" / "models" / "face_landmarker.task"
    if task_file.exists() and task_file.stat().st_size > 1_000_000:
        print(f"  [OK] MediaPipe FaceLandmarker bundle: {task_file.stat().st_size:,} bytes")
    else:
        print(f"  [FAIL] Missing or corrupt bundle: {task_file}")
        failures.append("face_landmarker.task")

    # Check FBX model
    fbx_file = ROOT / "metaHumanHead_52shapekeys_01.fbx"
    if fbx_file.exists():
        print(f"  [OK] Default 3D model: {fbx_file.name} ({fbx_file.stat().st_size:,} bytes)")
    else:
        print(f"  [WARN] Default 3D model not found at {fbx_file}")

    # Check GPU via nvidia-smi
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
        print(f"  [OK] GPU detected: {out}")
    except Exception:
        print("  [INFO] No NVIDIA GPU telemetry via nvidia-smi")

    # Check webcam with smart live-camera detection
    from facial_mocap.core.camera import WebcamCapture, probe_cameras, select_best_camera_index

    cams = probe_cameras(4)
    best_idx = select_best_camera_index(0, True)
    for c in cams:
        print(f"  [INFO] Probed {c.label}: {c.width}x{c.height} (std={c.std_mean:.1f})")
    cam = WebcamCapture(best_idx, 640, 480, 30, mirror=True)
    if cam.open():
        pkt = cam.read_frame()
        cam.release()
        if pkt is not None:
            print(f"  [OK] Selected live webcam index {best_idx}: {pkt.width}x{pkt.height}")
        else:
            print(f"  [WARN] Webcam index {best_idx} opened but returned no frame")
    else:
        print(f"  [WARN] Could not open webcam index {best_idx}")

    # Check OpenGL 3.3 Core Context via PySide6
    try:
        from OpenGL import GL
        from PySide6.QtGui import QSurfaceFormat
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
        from PySide6.QtWidgets import QApplication

        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        QSurfaceFormat.setDefaultFormat(fmt)
        app = QApplication.instance() or QApplication([])
        glw = QOpenGLWidget()
        glw.resize(64, 64)
        glw.show()
        app.processEvents()
        glw.makeCurrent()
        ver = GL.glGetString(GL.GL_VERSION)
        ren = GL.glGetString(GL.GL_RENDERER)
        glw.doneCurrent()
        glw.close()
        print(f"  [OK] OpenGL Context: {ver.decode() if ver else '?'} on {ren.decode() if ren else '?'}")
    except Exception as exc:
        print(f"  [FAIL] OpenGL verification failed: {exc}")
        failures.append("OpenGL")

    if failures:
        print(f"\nVerification FAILED: {failures}")
        return 1
    print("\nAll required checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
