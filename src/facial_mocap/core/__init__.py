"""Core webcam, tracking, smoothing, calibration, and retargeting modules."""

from facial_mocap.core.calibration import CalibrationManager
from facial_mocap.core.camera import (
    CameraDeviceInfo,
    LatestFrameBuffer,
    WebcamCapture,
    enumerate_cameras,
    probe_cameras,
    select_best_camera_index,
)
from facial_mocap.core.monitor import PerformanceMonitor
from facial_mocap.core.pipeline import MocapPipeline
from facial_mocap.core.preprocessing import ImagePreprocessor
from facial_mocap.core.retargeting import FacialRetargeter
from facial_mocap.core.smoothing import EMAFilter, MotionSmoother, NoOpFilter, OneEuroFilter
from facial_mocap.core.tracker import FaceTracker, draw_tracking_overlay
from facial_mocap.core.types import (
    FramePacket,
    HeadPose,
    LandmarkRegions,
    PerformanceSnapshot,
    RetargetedPose,
    TrackingResult,
)

__all__ = [
    "CameraDeviceInfo",
    "CalibrationManager",
    "EMAFilter",
    "FaceTracker",
    "FacialRetargeter",
    "FramePacket",
    "HeadPose",
    "ImagePreprocessor",
    "LandmarkRegions",
    "LatestFrameBuffer",
    "MocapPipeline",
    "MotionSmoother",
    "NoOpFilter",
    "OneEuroFilter",
    "PerformanceMonitor",
    "PerformanceSnapshot",
    "RetargetedPose",
    "TrackingResult",
    "WebcamCapture",
    "draw_tracking_overlay",
    "enumerate_cameras",
    "probe_cameras",
    "select_best_camera_index",
]
