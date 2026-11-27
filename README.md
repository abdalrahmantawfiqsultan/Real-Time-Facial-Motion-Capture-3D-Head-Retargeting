# Real-Time Facial Motion Capture & 3D Head Retargeting

A modular, Blender-free Python 3.11 desktop application for real-time facial motion capture from a laptop's built-in webcam and live 3D head animation using OpenCV, MediaPipe Face Landmarker, NumPy/SciPy, PySide6, and PyOpenGL.

## Features

- **Built-in Webcam Acquisition (`OpenCV`)**: Automatic Windows 11 MSMF/ANY/DSHOW backend fallback, configurable resolution (`640x480`, `1280x720`), FPS (`15/30/60`), horizontal mirroring, monotonic timestamps, and stale-frame dropping (`LatestFrameBuffer`).
- **Pretrained Facial Tracking (`MediaPipe FaceLandmarker`)**: Local CPU/XNNPACK inference extracting 478 3D facial landmarks grouped into 9 anatomical regions (`left_eye`, `right_eye`, `left_eyebrow`, `right_eyebrow`, `nose`, `outer_mouth`, `inner_mouth`, `jaw`, `face_contour`), 52 ARKit-compatible blendshape scores, and `4x4` facial transformation matrices (with `solvePnP` fallback).
- **Motion Processing & Calibration**:
  - Neutral pose & resting expression baseline calibration (`CalibrationManager`).
  - Selectable temporal smoothing: **None (Raw)**, **Exponential Moving Average (EMA)**, and **One Euro Filter** (Casiez et al., 2012) plus **Quaternion SLERP** rotational filtering.
  - Configurable expression mapping (`config/blendshape_mapping.json`) with gain, deadzone, clamping, L/R mirror swap, and alias resolution.
  - Head pose controls: sensitivity, axis inversions, offsets, and safe Euler rotation limits.
- **Pure-Python 3D Model Loading & Inspection**:
  - Supports **Binary FBX (v7100–7700)**, **GLB / glTF 2.0**, and **Wavefront OBJ/MTL** without requiring Blender.
  - Full `CompatibilityReport` inspecting mesh geometry, vertex/polygon counts, materials, textures, bones/rigging, morph targets, and clear warnings when a model lacks facial animation support.
- **Real-Time OpenGL 3.3 Core Rendering (`PySide6` + `PyOpenGL`)**:
  - Independent render loop (`QOpenGLWidget`) with 3-point studio Blinn-Phong lighting, dynamic smooth vertex normal recomputation after morph blending, interactive orbit/pan/zoom, and Studio Skin / Clay / Wireframe shading modes.
- **Performance Monitor & Scientific Evaluation**:
  - Live telemetry for Webcam FPS, Tracking FPS, Render FPS, End-to-End Latency (ms), CPU %, GPU %, RAM MB, and live event logging.
  - Labeled CSV session recorder and automated experiment suite generating CSV tables and Matplotlib plots.

## Architecture Overview

```
Webcam (CameraWorker) ──▶ LatestFrameBuffer (1-slot drop-stale)
                               │
                               ▼
                    TrackingWorker (MediaPipe + Smoothing + Calibration + Retargeting)
                               │                        │
                 preview_ready ▼                        ▼ get_latest_pose()
                        WebcamPanel              OpenGLHeadWidget (60 Hz QTimer)
                                                        │
                                                        ▼
                                               MorphTargetAnimator (V = V0 + w @ ΔV)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details.

## Technologies

- **Python 3.11**
- **OpenCV (`opencv-python`)** — webcam capture, preprocessing, CLAHE lighting enhancement, landmark overlay
- **MediaPipe (`mediapipe`)** — `FaceLandmarker` pretrained landmark, blendshape, and head transform inference
- **NumPy & SciPy** — vectorized morph blending, smooth normals, SVD orthonormalization, Euler/Quaternion rotations
- **PySide6** — multi-threaded desktop GUI
- **PyOpenGL** — OpenGL 3.3 Core 3D head rendering
- **Matplotlib & Pandas** — experimental analysis and visualization
- **psutil** — CPU & RAM utilization telemetry
- **pytest** — unit and integration test suite

## Installation

1. Ensure **Python 3.11** is installed.
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Verify the environment, OpenGL 3.3 context, MediaPipe bundle (`assets/models/face_landmarker.task`), and webcam:
   ```powershell
   python scripts/verify_environment.py
   ```

## Model Inspection & Loading

Inspect the provided MetaHuman head model (`metaHumanHead_52shapekeys_01.fbx`):
```powershell
python scripts/inspect_model.py metaHumanHead_52shapekeys_01.fbx
```
The desktop application automatically loads `metaHumanHead_52shapekeys_01.fbx` on startup, and you can load `.fbx`, `.glb`, `.gltf`, or `.obj` files at runtime via **Load 3D Model...**.

## Usage

Launch the complete desktop application:
```powershell
python main.py
```
Optional flags:
- `python main.py --autostart` — start webcam capture immediately on launch
- `python main.py --model path/to/head.glb` — load a custom 3D model on startup
- `python main.py --smoke-test 3` — launch, run live tracking/rendering for 3 seconds, and exit cleanly

Standalone stage prototypes:
- `python scripts/prototype_webcam.py` — Phase 2 webcam preview
- `python scripts/prototype_tracking.py` — Phase 3 MediaPipe facial tracking preview
- `python scripts/prototype_3d_viewer.py` — Phase 5 standalone 3D morph & rotation demo

Run unit & integration tests:
```powershell
python -m pytest -v
```

Run automated experimental evaluation (generates CSVs in `experiments/results/` and plots in `experiments/plots/`):
```powershell
python scripts/run_experiments.py --automated
```

## Known Limitations

- **Unembedded External Textures**: `metaHumanHead_52shapekeys_01.fbx` references an external `teeth_color_map.tga` path from its original authoring machine that is not packaged inside the FBX; the renderer detects this in the compatibility report and falls back to studio Blinn-Phong material presets.
- **FBX Format Scope**: The pure-Python FBX loader supports binary FBX (`v7100–v7700`); legacy ASCII FBX files are not supported.
- **Morph vs. Bone Rigging**: Skeletal `LimbNode`s are inspected and reported in `CompatibilityReport`, while real-time facial deformation drives morph targets (`BlendShape` / glTF `targets`). Models with neither morph targets nor facial bones display a clear warning and support head orientation only.
- **CPU MediaPipe Inference**: MediaPipe Python `0.10.14` runs via TFLite XNNPACK on CPU (`~30 FPS` matching the webcam); GPU acceleration is used for OpenGL 3.3 rendering.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Methodology](docs/METHODOLOGY.md)
- [Algorithms](docs/ALGORITHMS.md)
- [Datasets](docs/DATASETS.md)
- [Experiments](docs/EXPERIMENTS.md)
- [User Guide](docs/USER_GUIDE.md)
- [References](docs/REFERENCES.md)
