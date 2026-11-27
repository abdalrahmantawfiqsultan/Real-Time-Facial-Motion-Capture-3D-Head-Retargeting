"""Image preprocessing stage for MediaPipe facial tracking."""

from __future__ import annotations

import cv2
import numpy as np


class ImagePreprocessor:
    """Prepares BGR webcam frames into contiguous RGB arrays with optional lighting normalization."""

    def __init__(
        self,
        target_width: int | None = None,
        target_height: int | None = None,
        enhance_lighting: bool = False,
        clahe_clip_limit: float = 2.0,
    ) -> None:
        self.target_width = target_width
        self.target_height = target_height
        self.enhance_lighting = enhance_lighting
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(8, 8))

    def process(self, bgr_frame: np.ndarray) -> np.ndarray:
        """Convert BGR frame to contiguous RGB, resizing or normalizing lighting only when requested."""
        frame = bgr_frame
        if self.target_width and self.target_height:
            h, w = frame.shape[:2]
            if w != self.target_width or h != self.target_height:
                frame = cv2.resize(
                    frame,
                    (self.target_width, self.target_height),
                    interpolation=cv2.INTER_LINEAR,
                )

        if self.enhance_lighting:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            l_eq = self._clahe.apply(l_chan)
            frame = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb)
