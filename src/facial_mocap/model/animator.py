"""Real-time morph target weight evaluation and dynamic smooth normal updates."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from facial_mocap.model.structures import MeshData, ModelAsset, compute_smooth_normals


@dataclass
class MeshRenderState:
    """Live deformed vertex buffers for a single mesh."""

    mesh: MeshData
    vertices: np.ndarray  # (N, 3) float32
    normals: np.ndarray   # (N, 3) float32
    is_dirty: bool = True


class MorphTargetAnimator:
    """Evaluates linear blendshape deformations across all meshes in a ModelAsset."""

    def __init__(self, asset: ModelAsset) -> None:
        self.asset = asset
        self.states: list[MeshRenderState] = [
            MeshRenderState(
                mesh=m,
                vertices=m.base_vertices.copy(),
                normals=m.base_normals.copy(),
                is_dirty=True,
            )
            for m in asset.meshes
        ]
        self._last_weights: dict[str, float] = {}
        self._last_eval_ms: float = 0.0
        self.head_quaternion: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    @property
    def last_eval_ms(self) -> float:
        return self._last_eval_ms

    def apply_pose(
        self,
        morph_weights: dict[str, float],
        head_quaternion: np.ndarray | None = None,
    ) -> float:
        """Apply morph target weights across all matching meshes and update head quaternion."""
        t0 = time.perf_counter()
        if head_quaternion is not None:
            self.head_quaternion = np.asarray(head_quaternion, dtype=np.float64)

        for state in self.states:
            mesh = state.mesh
            if mesh.morph_deltas is None or not mesh.morph_target_names:
                continue

            w_vec = np.array(
                [float(morph_weights.get(name, 0.0)) for name in mesh.morph_target_names],
                dtype=np.float32,
            )
            if np.any(w_vec > 1e-5):
                # Dense GEMV: (K,) @ (K, N*3) -> (N*3,)
                disp = (w_vec @ mesh.morph_deltas).reshape(-1, 3)
                state.vertices = mesh.base_vertices + disp
                state.normals = compute_smooth_normals(state.vertices, mesh.indices)
            else:
                state.vertices = mesh.base_vertices.copy()
                state.normals = mesh.base_normals.copy()
            state.is_dirty = True

        self._last_weights = dict(morph_weights)
        self._last_eval_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_eval_ms

    def reset_neutral(self) -> None:
        """Restore neutral rest vertices and identity head orientation."""
        self.head_quaternion = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        for state in self.states:
            state.vertices = state.mesh.base_vertices.copy()
            state.normals = state.mesh.base_normals.copy()
            state.is_dirty = True
        self._last_weights.clear()
