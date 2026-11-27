"""PyOpenGL 3.3 Core QOpenGLWidget viewport with GPU TBO morph blending on NVIDIA RTX 3050."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from OpenGL import GL
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from facial_mocap.core.geometry import quaternion_to_rotation_matrix
from facial_mocap.core.types import RetargetedPose
from facial_mocap.model.structures import ModelAsset, compute_smooth_normals
from facial_mocap.rendering.shaders import FRAGMENT_SHADER_330, VERTEX_SHADER_330

logger = logging.getLogger(__name__)

MAX_SHADER_TARGETS = 64
DEFAULT_HEAD_PIVOT = np.array([0.0, 0.12, 0.0], dtype=np.float32)


def _perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-8)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-8)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _compile_program(vert_src: str, frag_src: str) -> int:
    def _compile(shader_type: int, src: str) -> int:
        sid = GL.glCreateShader(shader_type)
        GL.glShaderSource(sid, src)
        GL.glCompileShader(sid)
        if not GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS):
            log = GL.glGetShaderInfoLog(sid).decode(errors="replace")
            raise RuntimeError(f"Shader compile error: {log}")
        return sid

    vs = _compile(GL.GL_VERTEX_SHADER, vert_src)
    fs = _compile(GL.GL_FRAGMENT_SHADER, frag_src)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(prog).decode(errors="replace")
        raise RuntimeError(f"Shader link error: {log}")
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    return prog


def _resolve_part_colors(
    mesh_name: str, fallback_diff: tuple[float, float, float]
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, int]:
    """Provide studio skin/eye/teeth material colors and mesh kind id (0=head, 1=eye, 2=teeth)."""
    low = mesh_name.lower()
    if "eye" in low:
        return (0.93, 0.91, 0.90), (0.75, 0.75, 0.80), 96.0, 1
    if "teeth" in low or "mouth" in low:
        return (0.91, 0.89, 0.83), (0.45, 0.45, 0.45), 32.0, 2
    if "head" in low or "face" in low or "skin" in low or "mesh" in low:
        return (0.80, 0.63, 0.53), (0.28, 0.23, 0.20), 18.0, 0
    return fallback_diff, (0.35, 0.35, 0.35), 24.0, 0


def _create_tbo(data_rgba32f: np.ndarray) -> tuple[int, int]:
    """Allocate a GL_TEXTURE_BUFFER backed by a float32 (M, 4) VBO on GPU."""
    arr = np.ascontiguousarray(data_rgba32f, dtype=np.float32)
    buf_id = int(GL.glGenBuffers(1))
    GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, buf_id)
    GL.glBufferData(GL.GL_TEXTURE_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
    GL.glBindBuffer(GL.GL_TEXTURE_BUFFER, 0)

    tex_id = int(GL.glGenTextures(1))
    GL.glBindTexture(GL.GL_TEXTURE_BUFFER, tex_id)
    GL.glTexBuffer(GL.GL_TEXTURE_BUFFER, GL.GL_RGBA32F, buf_id)
    GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
    return buf_id, tex_id


@dataclass
class _MeshGLBuffers:
    vao: int
    vbo_pos: int
    vbo_norm: int
    ebo: int
    index_count: int
    num_verts: int
    morph_target_names: list[str]
    tbo_pos_buf: int
    tbo_pos_tex: int
    tbo_norm_buf: int
    tbo_norm_tex: int
    diffuse: tuple[float, float, float]
    specular: tuple[float, float, float]
    shininess: float
    mesh_kind: int
    eye_center: tuple[float, float, float]


class OpenGLHeadWidget(QOpenGLWidget):
    """Independent OpenGL 3.3 Core viewport performing GPU morph-target animation."""

    gl_initialized = Signal(str)  # Emits active GL_RENDERER string

    def __init__(self, parent=None, target_fps: int = 60) -> None:
        super().__init__(parent)
        self._program: int = 0
        self._gl_ready = False
        self._gpu_renderer_name: str = ""
        self._asset: ModelAsset | None = None
        self._buffers: list[_MeshGLBuffers] = []
        self._pending_upload = False
        self._dummy_tbo_buf: int = 0
        self._dummy_tbo_tex: int = 0

        # Animation state (evaluated directly on GPU via TBO uniforms)
        self._morph_weights: dict[str, float] = {}
        self._head_quaternion: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        # Eye-level straight-on default camera framing
        self._cam_yaw = 0.0
        self._cam_pitch = -6.0
        self._cam_dist = 2.95
        self._cam_pan = np.array([0.0, 0.16, 0.0], dtype=np.float32)
        self._last_mouse: QPoint | None = None
        self._mouse_button: Qt.MouseButton | None = None

        self._shading_mode = "studio_skin"
        self._wireframe = False

        self._pose_provider: Callable[[], RetargetedPose | None] | None = None
        self._render_tick_cb: Callable[[float | None], None] | None = None

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(max(8, int(1000 / max(1, target_fps))))

    @property
    def gpu_renderer_name(self) -> str:
        return self._gpu_renderer_name

    def set_pose_provider(
        self,
        provider: Callable[[], RetargetedPose | None],
        render_tick_cb: Callable[[float | None], None] | None = None,
    ) -> None:
        self._pose_provider = provider
        self._render_tick_cb = render_tick_cb

    def load_asset(self, asset: ModelAsset) -> None:
        self._asset = asset
        self._morph_weights = {}
        self._head_quaternion = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._pending_upload = True
        self.update()

    def set_shading_mode(self, mode: str) -> None:
        self._shading_mode = mode
        self._wireframe = mode == "wireframe"
        self.update()

    def set_wireframe(self, enabled: bool) -> None:
        self._wireframe = enabled
        self.update()

    def reset_camera(self) -> None:
        self._cam_yaw = 0.0
        self._cam_pitch = -6.0
        self._cam_dist = 2.95
        self._cam_pan[:] = np.array([0.0, 0.16, 0.0], dtype=np.float32)
        self.update()

    def zoom_by(self, delta: float) -> None:
        self._cam_dist = float(np.clip(self._cam_dist + delta, 1.1, 10.0))
        self.update()

    def rotate_view(self, dyaw: float, dpitch: float) -> None:
        self._cam_yaw += dyaw
        self._cam_pitch = float(np.clip(self._cam_pitch + dpitch, -80.0, 80.0))
        self.update()

    def update_animation(
        self,
        morph_weights: dict[str, float],
        head_quaternion: np.ndarray,
    ) -> None:
        self._morph_weights = dict(morph_weights)
        self._head_quaternion = np.asarray(head_quaternion, dtype=np.float64)

    def _on_tick(self) -> None:
        capture_ts: float | None = None
        if self._pose_provider is not None:
            pose = self._pose_provider()
            if pose is not None:
                capture_ts = pose.capture_ts
                if pose.face_detected:
                    self._morph_weights = dict(pose.morph_weights)
                    self._head_quaternion = np.asarray(pose.head_quaternion, dtype=np.float64)
        self.update()
        if self._render_tick_cb is not None:
            self._render_tick_cb(capture_ts)

    def _free_gl_buffers(self) -> None:
        if not self._gl_ready:
            return
        for b in self._buffers:
            GL.glDeleteBuffers(3, [b.vbo_pos, b.vbo_norm, b.ebo])
            if b.tbo_pos_buf:
                GL.glDeleteBuffers(1, [b.tbo_pos_buf])
            if b.tbo_norm_buf:
                GL.glDeleteBuffers(1, [b.tbo_norm_buf])
            if b.tbo_pos_tex:
                GL.glDeleteTextures(1, [b.tbo_pos_tex])
            if b.tbo_norm_tex:
                GL.glDeleteTextures(1, [b.tbo_norm_tex])
            GL.glDeleteVertexArrays(1, [b.vao])
        self._buffers.clear()

    def _upload_asset_buffers(self) -> None:
        self._free_gl_buffers()
        if self._asset is None:
            self._pending_upload = False
            return

        for mesh in self._asset.meshes:
            mat = (
                self._asset.materials[mesh.material_index]
                if 0 <= mesh.material_index < len(self._asset.materials)
                else None
            )
            fallback_diff = mat.diffuse_color if mat else (0.76, 0.62, 0.54)
            diff, spec, shin, mesh_kind = _resolve_part_colors(mesh.name, fallback_diff)

            vao = int(GL.glGenVertexArrays(1))
            vbo_pos = int(GL.glGenBuffers(1))
            vbo_norm = int(GL.glGenBuffers(1))
            ebo = int(GL.glGenBuffers(1))

            GL.glBindVertexArray(vao)

            verts = np.ascontiguousarray(mesh.base_vertices, dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_pos)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glEnableVertexAttribArray(0)

            norms = np.ascontiguousarray(mesh.base_normals, dtype=np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo_norm)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, norms.nbytes, norms, GL.GL_STATIC_DRAW)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glEnableVertexAttribArray(1)

            indices = np.ascontiguousarray(mesh.indices.reshape(-1), dtype=np.uint32)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)

            GL.glBindVertexArray(0)

            # Pack position & precomputed smooth normal deltas into GPU Texture Buffer Objects (TBOs)
            tbo_pos_buf = tbo_pos_tex = tbo_norm_buf = tbo_norm_tex = 0
            target_names = list(mesh.morph_target_names[:MAX_SHADER_TARGETS])
            if mesh.morph_deltas is not None and target_names:
                k_cnt = len(target_names)
                n_verts = mesh.vertex_count
                dv_3d = mesh.morph_deltas[:k_cnt].reshape(k_cnt, n_verts, 3)

                pos_rgba = np.zeros((k_cnt * n_verts, 4), dtype=np.float32)
                pos_rgba[:, :3] = dv_3d.reshape(-1, 3)
                tbo_pos_buf, tbo_pos_tex = _create_tbo(pos_rgba)

                norm_rgba = np.zeros((k_cnt * n_verts, 4), dtype=np.float32)
                for k in range(k_cnt):
                    dn = compute_smooth_normals(mesh.base_vertices + dv_3d[k], mesh.indices) - mesh.base_normals
                    norm_rgba[k * n_verts : (k + 1) * n_verts, :3] = dn
                tbo_norm_buf, tbo_norm_tex = _create_tbo(norm_rgba)

            eye_center = tuple(float(x) for x in mesh.base_vertices.mean(axis=0))
            self._buffers.append(
                _MeshGLBuffers(
                    vao=vao,
                    vbo_pos=vbo_pos,
                    vbo_norm=vbo_norm,
                    ebo=ebo,
                    index_count=int(indices.size),
                    num_verts=mesh.vertex_count,
                    morph_target_names=target_names,
                    tbo_pos_buf=tbo_pos_buf,
                    tbo_pos_tex=tbo_pos_tex,
                    tbo_norm_buf=tbo_norm_buf,
                    tbo_norm_tex=tbo_norm_tex,
                    diffuse=diff,
                    specular=spec,
                    shininess=shin,
                    mesh_kind=mesh_kind,
                    eye_center=eye_center,
                )
            )
        self._pending_upload = False

    def initializeGL(self) -> None:
        GL.glClearColor(0.10, 0.11, 0.14, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_MULTISAMPLE)
        self._program = _compile_program(VERTEX_SHADER_330, FRAGMENT_SHADER_330)
        self._dummy_tbo_buf, self._dummy_tbo_tex = _create_tbo(np.zeros((1, 4), dtype=np.float32))

        ren = GL.glGetString(GL.GL_RENDERER)
        self._gpu_renderer_name = ren.decode(errors="replace") if ren else "OpenGL 3.3"
        logger.info("OpenGL initialized on GPU: %s", self._gpu_renderer_name)
        self.gl_initialized.emit(self._gpu_renderer_name)

        self._gl_ready = True
        if self._asset is not None:
            self._upload_asset_buffers()

    def resizeGL(self, w: int, h: int) -> None:
        GL.glViewport(0, 0, max(1, w), max(1, h))

    def paintGL(self) -> None:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._gl_ready or self._program == 0:
            return
        if self._pending_upload:
            self._upload_asset_buffers()
        if not self._buffers:
            return

        GL.glUseProgram(self._program)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE if self._wireframe else GL.GL_FILL)

        aspect = self.width() / max(1, self.height())
        proj = _perspective(35.0, aspect, 0.1, 50.0)

        yr = math.radians(self._cam_yaw)
        pr = math.radians(self._cam_pitch)
        eye = np.array(
            [
                self._cam_dist * math.cos(pr) * math.sin(yr),
                self._cam_dist * math.sin(pr),
                self._cam_dist * math.cos(pr) * math.cos(yr),
            ],
            dtype=np.float32,
        ) + self._cam_pan
        target = self._cam_pan.copy()
        view = _look_at(eye, target, np.array([0.0, 1.0, 0.0], dtype=np.float32))

        # Rotate head around cranial/neck pivot rather than mesh bounding-box origin
        rot = quaternion_to_rotation_matrix(self._head_quaternion).astype(np.float32)
        t_pos = np.eye(4, dtype=np.float32)
        t_pos[:3, 3] = DEFAULT_HEAD_PIVOT
        t_neg = np.eye(4, dtype=np.float32)
        t_neg[:3, 3] = -DEFAULT_HEAD_PIVOT
        r4 = np.eye(4, dtype=np.float32)
        r4[:3, :3] = rot
        model = t_pos @ r4 @ t_neg
        normal_mat = np.linalg.inv(model[:3, :3]).T.astype(np.float32)

        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._program, "uModel"), 1, GL.GL_TRUE, model)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._program, "uView"), 1, GL.GL_TRUE, view)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._program, "uProj"), 1, GL.GL_TRUE, proj)
        GL.glUniformMatrix3fv(GL.glGetUniformLocation(self._program, "uNormalMat"), 1, GL.GL_TRUE, normal_mat)
        GL.glUniform3fv(GL.glGetUniformLocation(self._program, "uCameraPos"), 1, eye)
        GL.glUniform1i(
            GL.glGetUniformLocation(self._program, "uShadingMode"),
            1 if self._shading_mode == "clay" else 0,
        )
        GL.glUniform1i(GL.glGetUniformLocation(self._program, "uPosDeltas"), 0)
        GL.glUniform1i(GL.glGetUniformLocation(self._program, "uNormDeltas"), 1)

        loc_num_targets = GL.glGetUniformLocation(self._program, "uNumTargets")
        loc_num_verts = GL.glGetUniformLocation(self._program, "uNumVerts")
        loc_weights = GL.glGetUniformLocation(self._program, "uWeights")
        loc_diff = GL.glGetUniformLocation(self._program, "uDiffuseColor")
        loc_spec = GL.glGetUniformLocation(self._program, "uSpecularColor")
        loc_shin = GL.glGetUniformLocation(self._program, "uShininess")
        loc_kind = GL.glGetUniformLocation(self._program, "uMeshKind")
        loc_eye_ctr = GL.glGetUniformLocation(self._program, "uEyeCenter")

        weights_buf = np.zeros(MAX_SHADER_TARGETS, dtype=np.float32)
        for buf in self._buffers:
            n_t = len(buf.morph_target_names)
            GL.glUniform1i(loc_num_targets, n_t)
            GL.glUniform1i(loc_num_verts, buf.num_verts)
            if n_t > 0:
                weights_buf[:n_t] = [
                    float(self._morph_weights.get(name, 0.0)) for name in buf.morph_target_names
                ]
                GL.glUniform1fv(loc_weights, n_t, weights_buf[:n_t])

            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, buf.tbo_pos_tex or self._dummy_tbo_tex)
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_BUFFER, buf.tbo_norm_tex or self._dummy_tbo_tex)

            GL.glUniform3f(loc_diff, *buf.diffuse)
            GL.glUniform3f(loc_spec, *buf.specular)
            GL.glUniform1f(loc_shin, buf.shininess)
            GL.glUniform1i(loc_kind, buf.mesh_kind)
            GL.glUniform3f(loc_eye_ctr, *buf.eye_center)

            GL.glBindVertexArray(buf.vao)
            GL.glDrawElements(GL.GL_TRIANGLES, buf.index_count, GL.GL_UNSIGNED_INT, None)

        GL.glBindVertexArray(0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_BUFFER, 0)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = event.position().toPoint()
        self._mouse_button = event.button()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None:
            return
        cur = event.position().toPoint()
        dx = cur.x() - self._last_mouse.x()
        dy = cur.y() - self._last_mouse.y()
        self._last_mouse = cur

        if self._mouse_button == Qt.MouseButton.LeftButton:
            self.rotate_view(-dx * 0.45, dy * 0.45)
        elif self._mouse_button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._cam_pan[0] -= dx * 0.003 * self._cam_dist
            self._cam_pan[1] += dy * 0.003 * self._cam_dist
            self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y() / 120.0
        self.zoom_by(-delta * 0.22)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.makeCurrent()
        self._free_gl_buffers()
        if self._dummy_tbo_buf:
            GL.glDeleteBuffers(1, [self._dummy_tbo_buf])
            self._dummy_tbo_buf = 0
        if self._dummy_tbo_tex:
            GL.glDeleteTextures(1, [self._dummy_tbo_tex])
            self._dummy_tbo_tex = 0
        if self._program:
            GL.glDeleteProgram(self._program)
            self._program = 0
        self.doneCurrent()
        super().closeEvent(event)
