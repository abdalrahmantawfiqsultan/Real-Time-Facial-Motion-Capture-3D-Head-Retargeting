# System Architecture

## 1. High-Level Overview

The application uses a decoupled, multi-threaded producer-consumer architecture so that webcam acquisition, MediaPipe inference, and OpenGL 3D rendering operate asynchronously without blocking the PySide6 GUI main thread.

```mermaid
flowchart LR
    Cam["Webcam (OpenCV MSMF)"] --> CW["CameraWorker (QThread)"]
    CW -->|put(FramePacket)| LFB["LatestFrameBuffer (1-slot drop-stale)"]
    LFB -->|get_latest()| TW["TrackingWorker (QThread)"]
    TW --> Prep["ImagePreprocessor"]
    Prep --> MP["FaceTracker (MediaPipe VIDEO)"]
    MP --> Cal["CalibrationManager"]
    Cal --> Ret["FacialRetargeter"]
    Ret --> Smt["MotionSmoother (EMA / 1€ / SLERP)"]
    Smt -->|pose_updated| Pipe["MocapPipeline"]
    TW -->|preview_ready| WP["WebcamPanel (Qt UI)"]
    Pipe -->|get_latest_pose()| GL["OpenGLHeadWidget (60 Hz QTimer)"]
    GL --> Anim["MorphTargetAnimator"]
```

## 2. Component Responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| Configuration | `src/facial_mocap/config.py` | JSON config loading/saving (`AppConfig`, `CameraConfig`, `RetargetingConfig`, `SmoothingConfig`). |
| Acquisition | `src/facial_mocap/core/camera.py` | `WebcamCapture` (MSMF/ANY/DSHOW fallback, reconnects, timestamps) and `LatestFrameBuffer`. |
| Preprocessing | `src/facial_mocap/core/preprocessing.py` | `ImagePreprocessor` (optional resize, optional LAB CLAHE lighting boost, BGR→RGB). |
| Tracking | `src/facial_mocap/core/tracker.py` | `FaceTracker` wrapping MediaPipe `FaceLandmarker`, region grouping, landmark overlay drawing. |
| Geometry | `src/facial_mocap/core/geometry.py` | Matrix/Quaternion/Euler conversions, SLERP, coordinate mapping, `solvePnP` fallback. |
| Calibration | `src/facial_mocap/core/calibration.py` | `CalibrationManager` capturing multi-frame neutral head quaternion $q_0$ and blendshape baseline $b_0$. |
| Smoothing | `src/facial_mocap/core/smoothing.py` | `NoOpFilter`, `EMAFilter`, `OneEuroFilter`, `QuaternionSlerpFilter`, `MotionSmoother`. |
| Retargeting | `src/facial_mocap/core/retargeting.py` | `FacialRetargeter` applying configurable `blendshape_mapping.json` rules and rotation controls. |
| Telemetry | `src/facial_mocap/core/monitor.py` | `PerformanceMonitor` tracking rolling FPS, E2E latency, CPU %, GPU %, and RAM MB. |
| Orchestration | `src/facial_mocap/core/pipeline.py` | `MocapPipeline`, `CameraWorker`, `TrackingWorker` thread lifecycle management. |
| Model Layer | `src/facial_mocap/model/` | Pure-Python binary FBX (`fbx_loader.py`), glTF/GLB (`gltf_loader.py`), OBJ (`obj_loader.py`), `ModelAsset`, `CompatibilityReport`, and `MorphTargetAnimator`. |
| Rendering | `src/facial_mocap/rendering/` | Abstract `HeadRenderer` interface (`base.py`), GLSL 330 shaders (`shaders.py`), and `OpenGLHeadWidget`. |
| Desktop UI | `src/facial_mocap/gui/` | `MainWindow`, `WebcamPanel`, `ControlPanel`, `PerformancePanel`, `ModelReportDialog`. |
| Evaluation | `src/facial_mocap/evaluation/` | `metrics.py`, `recorder.py`, `experiments.py`, `plotting.py`. |

## 3. Threading & Stale-Frame Policy

1. **`CameraWorker` (`QThread`)**: Continuously reads frames from OpenCV `VideoCapture`, stamps each frame with `time.perf_counter()`, mirrors horizontally if configured, and writes into `LatestFrameBuffer`. If the previous frame has not yet been consumed by `TrackingWorker`, `LatestFrameBuffer.put()` overwrites it and increments `dropped_frames`, guaranteeing that inference never queues stale frames.
2. **`TrackingWorker` (`QThread`)**: Blocks cleanly on `LatestFrameBuffer.get_latest()`, converts BGR to RGB, runs MediaPipe `FaceLandmarker.detect_for_video()`, applies calibration, retargeting, and temporal smoothing, stores the latest `RetargetedPose` under a lightweight mutex in `MocapPipeline`, and emits `preview_ready` for the GUI webcam label.
3. **GUI / OpenGL Thread (`MainWindow` + `OpenGLHeadWidget`)**: An independent `QTimer` (~60 Hz / 16 ms) polls `MocapPipeline.get_latest_pose()`, evaluates `MorphTargetAnimator.apply_pose()` (`V = V_base + w @ ΔV`), updates dynamic vertex/normal VBOs via `glBufferSubData`, and draws the 3D head.

## 4. Model Loading & Renderer Decoupling

All format loaders (`fbx_loader.py`, `gltf_loader.py`, `obj_loader.py`) emit a uniform `ModelAsset` composed of `MeshData` objects (triangulated geometry + dense `(K, N*3)` `float32` morph delta matrices), `MaterialData`, `BoneInfo`, and a `CompatibilityReport`. `OpenGLHeadWidget` implements `HeadRenderer` and consumes only `ModelAsset` + `MorphTargetAnimator`, allowing the rendering backend (e.g., Vulkan, PyVista, or WebGPU) to be swapped without touching the tracking or model-loading layers.
