# Processing Pipeline Methodology

This document details the nine sequential and concurrent stages of the facial motion capture and 3D head retargeting pipeline.

## 1. Real-Time Video Acquisition (`core/camera.py`)

- **Device & Backend Selection**: Opens camera index `0` (configurable) using Windows-compatible OpenCV VideoCapture backends in priority order: `[CAP_MSMF, CAP_ANY, CAP_DSHOW]`. Testing on Windows 11 showed `CAP_DSHOW` can raise C++ exceptions on certain Integrated Webcams, whereas `CAP_MSMF` opens reliably.
- **Configuration**: Sets requested frame width (`640x480` or `1280x720`), height, target FPS (`15/30/60`), and internal buffer size (`1`).
- **Timestamps & Mirroring**: Each captured frame receives a high-resolution monotonic `time.perf_counter()` timestamp (`capture_ts`) before optional horizontal `cv2.flip(frame, 1)` mirroring.
- **Error Recovery**: Consecutive read failures (`>= 15`) trigger automatic device reopening without crashing the worker thread.

## 2. Image Preprocessing (`core/preprocessing.py`)

- Converts BGR frames to contiguous RGB (`cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`), minimizing per-frame memory copies.
- Supports optional resizing when a target resolution differs from the capture resolution.
- Provides optional **CLAHE (Contrast Limited Adaptive Histogram Equalization)** in CIE LAB luminance (`L` channel, `clipLimit=2.0`, `8x8` tiles) to stabilize landmark tracking under low or uneven illumination.

## 3. Pretrained Model Inference (`core/tracker.py`)

- Uses MediaPipe `FaceLandmarker` (`assets/models/face_landmarker.task`, float16 TFLite bundle) in `RunningMode.VIDEO` with strictly monotonically increasing integer millisecond timestamps.
- Outputs:
  - `face_landmarks`: 478 normalized 3D landmarks `(x, y, z)`.
  - `face_blendshapes`: 52 blendshape category scores (`_neutral` plus 51 ARKit facial action weights).
  - `facial_transformation_matrixes`: `4x4` rigid metric head pose transform.

## 4. 3D Facial Landmark Extraction (`core/tracker.py`)

- Organizes the 478 landmarks into 9 semantic anatomical regions via `REGION_INDICES`:
  - `left_eye`, `right_eye` (16 points each)
  - `left_eyebrow`, `right_eyebrow` (10 points each)
  - `nose` (12 points)
  - `outer_mouth`, `inner_mouth` (20 points each)
  - `jaw` (21 points)
  - `face_contour` (36 points)

## 5. Facial Expression Estimation (`core/tracker.py` & `core/retargeting.py`)

- Extracts all 51 non-neutral MediaPipe blendshape scores in `[0.0, 1.0]`.
- When neutral calibration is active, subtracts each channel's resting neutral baseline and rescales remaining dynamic range to `[0.0, 1.0]`.

## 6. Head Pose Estimation (`core/geometry.py`)

- Extracts the `3x3` rotation component from MediaPipe's `4x4` facial transformation matrix, orthonormalizes it via SVD (`U @ V^T`), and converts camera-space orientation to OpenGL right-handed Y-up / +Z-front coordinates (accounting for horizontal mirroring).
- Decomposes orientation into intrinsic `YXZ` Euler angles `(yaw, pitch, roll)` in degrees and unit quaternions `[x, y, z, w]`.
- Includes an OpenCV `cv2.solvePnP` 6-point canonical face fallback if the transformation matrix is unavailable.

## 7. Facial Motion Retargeting (`core/retargeting.py`)

- Loads configurable rules from `config/blendshape_mapping.json`. Each rule defines `source`, `target`, `gain`, `min_val`, `max_val`, `deadzone`, and `aliases`.
- Supports target-name alias resolution for non-ARKit models, optional Left/Right mirror swapping, expression sensitivity scaling, and rotation controls (axis inversions, Euler offsets, sensitivity, and safe angle limits).

## 8. Temporal Motion Smoothing (`core/smoothing.py`)

- Applies causal real-time filtering independently per blendshape channel and via spherical linear interpolation (SLERP) for head rotation:
  - **None**: Zero-latency raw output.
  - **EMA**: Fixed-weight exponential moving average.
  - **One Euro Filter**: Speed-adaptive low-pass cutoff balancing static jitter removal with low-lag fast motion tracking.

## 9. Real-Time 3D Rendering (`model/animator.py` & `rendering/opengl_widget.py`)

- `MorphTargetAnimator` broadcasts each retargeted morph weight to every mesh in the `ModelAsset` that owns that target name (for example, `jawOpen` drives both `head_lod0_ORIGINAL` and `teeth_ORIGINAL` in the MetaHuman FBX).
- Evaluates `V = V_base + w @ ΔV`, recomputes area-weighted smooth vertex normals via vectorized NumPy scatter-add, streams updated position/normal VBOs via `glBufferSubData`, and renders at ~60 Hz with 3-point Blinn-Phong studio lighting.
