"""Configure Windows 11 High-Performance GPU (NVIDIA RTX 3050) for Python and verify OpenGL renderer."""

from __future__ import annotations

import os
import sys
import winreg


def set_high_performance_gpu(exe_path: str) -> None:
    key_path = r"Software\Microsoft\DirectX\UserGpuPreferences"
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, exe_path, 0, winreg.REG_SZ, "GpuPreference=2;")
    print(f"Set UserGpuPreferences: {exe_path} -> GpuPreference=2;")


def verify_gl_renderer() -> str:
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
    w = QOpenGLWidget()
    w.resize(64, 64)
    w.show()
    app.processEvents()
    w.makeCurrent()
    ver = GL.glGetString(GL.GL_VERSION)
    ren = GL.glGetString(GL.GL_RENDERER)
    w.doneCurrent()
    w.close()
    ver_s = ver.decode() if ver else "unknown"
    ren_s = ren.decode() if ren else "unknown"
    print(f"OpenGL Version:  {ver_s}")
    print(f"OpenGL Renderer: {ren_s}")
    return ren_s


def main() -> int:
    exe = os.path.abspath(sys.executable)
    set_high_performance_gpu(exe)
    # Also set for pythonw.exe in same directory if present
    pythonw = os.path.join(os.path.dirname(exe), "pythonw.exe")
    if os.path.exists(pythonw):
        set_high_performance_gpu(pythonw)

    ren = verify_gl_renderer()
    if "NVIDIA" in ren.upper() or "RTX" in ren.upper():
        print("[OK] NVIDIA GPU is active for OpenGL rendering.")
        return 0
    print("[WARN] OpenGL did not report NVIDIA GPU in this process; a fresh process may be required.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
