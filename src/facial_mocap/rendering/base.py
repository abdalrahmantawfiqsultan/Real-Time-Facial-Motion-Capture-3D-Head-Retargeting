"""Abstract renderer interface decoupling 3D model rendering from facial tracking."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from facial_mocap.model.structures import ModelAsset


class HeadRenderer(ABC):
    """Renderer-agnostic interface for 3D head display and real-time animation."""

    @abstractmethod
    def load_asset(self, asset: ModelAsset) -> None:
        """Upload a ModelAsset's meshes and materials to the rendering backend."""

    @abstractmethod
    def update_animation(
        self,
        morph_weights: dict[str, float],
        head_quaternion: np.ndarray,
    ) -> None:
        """Update live facial expressions and head orientation."""

    @abstractmethod
    def reset_camera(self) -> None:
        """Reset viewport camera to default front-facing framing."""

    @abstractmethod
    def set_wireframe(self, enabled: bool) -> None:
        """Toggle wireframe rendering."""
