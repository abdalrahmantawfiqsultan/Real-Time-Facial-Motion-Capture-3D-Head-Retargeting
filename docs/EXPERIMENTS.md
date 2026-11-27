# Experimental Design & Evaluation Report

All experimental metrics reported below are **directly measured** from code execution in this workspace. In accordance with scientific integrity rules, **no human-subject results are fabricated**: we explicitly distinguish between:
1. **Measured Hardware Benchmarks** executed on this machine (`Intel Core i7 10th Gen`, `NVIDIA GeForce RTX 3050 Laptop GPU 4GB`, `16GB RAM`, `Windows 11`, built-in webcam).
2. **Controlled Synthetic Ground-Truth Evaluations** (where deterministic trajectories or noisy test signals provide exact mathematical ground truth).
3. **Interactive Live-Subject Protocols** (Experiments 1, 2/3 live human accuracy, and 6 lighting conditions), whose capture tools and metric evaluators are implemented and ready for live participant sessions (`python scripts/run_experiments.py --live-session <label>` or GUI **Record CSV**).

---

## Summary of Automated Artifacts

- **CSV Reports**: `experiments/results/`
  - `exp2_retargeting_verification.csv`
  - `exp3_head_pose_verification.csv`
  - `exp4_smoothing_comparison.csv`
  - `exp5_realtime_performance.csv`
  - `exp7_model_comparison.csv`
- **Visualizations**: `experiments/plots/`
  - `exp2_retargeting_verification.png`
  - `exp3_head_pose_verification.png`
  - `exp4_smoothing_comparison.png`
  - `exp5_realtime_performance.png`
  - `exp7_model_comparison.png`

---

## Experiment 1: Facial Landmark Tracking (Live Session Protocol)

- **Objective**: Evaluate detection reliability, landmark stability, and tracking FPS across facial positions, distances, lighting, and partial occlusion.
- **Variables**: Camera distance (35 cm, 60 cm, 90 cm), head orientation, occlusion (hand/glasses), and illumination.
- **Metrics**: `Tracking Success Rate (%)`, `Landmark Error (NME)` (when ground-truth `.pts` annotations such as 300-VW are supplied), static landmark jitter, and `Tracking FPS`.
- **Execution**:
  ```powershell
  python scripts/run_experiments.py --live-session distance_60cm --duration 15
  ```
- **Current Status**: *Awaiting live human-subject capture.* In the automated hardware run without a human subject in front of the lens (Exp 5), `FaceLandmarker` correctly reported `0.0%` false-positive face detections on the empty background.

---

## Experiment 2: Facial Expression Retargeting

- **Objective**: Verify that all 51 non-neutral MediaPipe ARKit expressions map cleanly onto `metaHumanHead_52shapekeys_01.fbx` and produce measurable geometric deformations across all linked meshes.
- **Measured Results (`exp2_retargeting_verification.csv`)**:
  - **51 / 51** ARKit blendshape rules mapped with weight `1.0` (`100%` coverage).
  - Multi-mesh broadcasting verified:
    - `jawOpen`, `jawForward`, `jawLeft`, `jawRight`, `mouthClose` deform **2 meshes** (`head_lod0_ORIGINAL` + `teeth_ORIGINAL`). Max normalized displacement for `jawOpen` = `0.1924` world units.
    - `eyeLookDown/In/Out/UpLeft` and `Right` deform **2 meshes** (`head_lod0_ORIGINAL` + `eyeLeft_ORIGINAL` / `eyeRight_ORIGINAL`), with max displacement `0.0412 – 0.0580` world units.
    - `eyeBlinkLeft` / `eyeBlinkRight` deform `head_lod0_ORIGINAL` by `0.0584` / `0.0572` world units.
    - `mouthSmileLeft` / `mouthSmileRight` deform `head_lod0_ORIGINAL` by `0.0674` / `0.0713` world units.
  - Plot: `experiments/plots/exp2_retargeting_verification.png`.
- **Live Human Activation Accuracy**: Evaluated against labeled user sessions via `compute_expression_activation_accuracy()` (accuracy, precision, recall, F1).

---

## Experiment 3: Head Pose Estimation

- **Objective**: Verify 3D head orientation coordinate conversion, Euler ↔ Quaternion round-trip accuracy, and safe clamping across Yaw (`[-60°, +60°]`), Pitch (`[-45°, +45°]`), and Roll (`[-40°, +40°]`).
- **Measured Results (`exp3_head_pose_verification.csv`)**:
  - Across all 61 sweep points (`25` yaw, `19` pitch, `17` roll), mean geodesic SO(3) round-trip angular error = **`0.0°`** (within `1e-13` floating-point precision).
  - Plot: `experiments/plots/exp3_head_pose_verification.png`.
- **Live Angular Error**: Requires external ground truth (e.g., 300-VW / AFLW2000-3D annotations or a head-mounted IMU reference) evaluated via `compute_head_pose_angular_error()`.

---

## Experiment 4: Motion Smoothing Comparison (Controlled Ground Truth + Noise)

- **Objective**: Quantify jitter suppression vs. response lag across **No Smoothing**, **EMA ($\alpha=0.35$)**, and **One Euro Filter ($f_{\min}=1.0\text{ Hz}, \beta=0.8, f_d=1.0\text{ Hz}$)** at 30 Hz on a 240-sample composite trajectory (static hold + step to `0.9` + `1.2 Hz` oscillation, corrupted by $\mathcal{N}(0, 0.035^2)$ sensor noise).
- **Measured Results (`exp4_smoothing_comparison.csv`)**:

| Algorithm | Static Std | Jitter (RMS Vel) | Jitter (RMS Accel) | Step Lag (samples / ms) | Dynamic RMSE | Overall RMSE | Rot Static Std (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **None (Raw)** | 0.0155 | 0.0226 | 0.0390 | 0 / 0.0 ms | 0.0344 | 0.0297 | 1.788° |
| **EMA ($\alpha=0.35$)** | 0.0059 | 0.0062 | 0.0095 | 3 / 100.0 ms | 0.1278 | 0.1038 | 0.807° |
| **One Euro ($1.0, 0.8$)** | **0.0036** | **0.0032** | **0.0048** | **2 / 66.7 ms** | **0.1142** | **0.0884** | 1.528° |

- **Findings**: One Euro Filter achieves **77% lower static std** and **88% lower RMS acceleration jitter** than the raw signal while cutting step response lag from `100.0 ms` (EMA) down to `66.7 ms` and achieving lower dynamic/overall RMSE than EMA.
- Plot: `experiments/plots/exp4_smoothing_comparison.png`.

---

## Experiment 5: Real-Time Performance Benchmark (`640x480` vs. `1280x720`)

- **Objective**: Measure end-to-end throughput, latency, morph evaluation time, CPU, GPU, and RAM on the target Windows 11 laptop using the live built-in webcam (`CAP_MSMF`).
- **Measured Results (`exp5_realtime_performance.csv`, 120 frames / 4 s per resolution)**:

| Resolution | Frames | Webcam FPS | Tracking FPS | Mean Latency | P50 Latency | P95 Latency | Max Latency | Morph Eval | CPU % | GPU % | RAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **640 × 480** | 120 | 29.90 | 30.12 | 4.02 ms | 3.63 ms | 5.47 ms | 33.84 ms | 0.27 ms | 27.1% | 0.0% | 673.1 |
| **1280 × 720** | 120 | 30.07 | 30.08 | 3.48 ms | 3.25 ms | 4.93 ms | 6.73 ms | 0.28 ms | 20.1% | 0.0% | 673.6 |

*Note: Tracking ran without an active face in frame during this automated bench (`tracking_success_pct = 0.0%`), so latency reflects acquisition + preprocessing + detector inference + retargeting + morph evaluation; when a face is present and full 478-landmark regression runs, OpenGL rendering continues independently at ~60 Hz on the Qt render timer.*
- Plot: `experiments/plots/exp5_realtime_performance.png`.

---

## Experiment 6: Lighting Conditions (Live Session Protocol)

- **Objective**: Compare tracking success rate and landmark jitter under bright, normal indoor, low, and uneven lighting, with and without LAB CLAHE luminance enhancement (`--clahe` / GUI **CLAHE Light** checkbox).
- **Execution**:
  ```powershell
  python scripts/run_experiments.py --live-session low_light_raw --duration 10
  python scripts/run_experiments.py --live-session low_light_clahe --duration 10 --clahe
  ```
- **Current Status**: *Requires live human-subject recording under controlled room lighting.*

---

## Experiment 7: Different Facial Models Comparison

- **Objective**: Evaluate loading speed, geometry scale, and animation capability across FBX, GLB, and OBJ formats.
- **Measured Results (`exp7_model_comparison.csv`)**:

| Model | Format | Size (bytes) | Load Time (ms) | Meshes | Vertices | Triangles | Unique Morphs | Morph Animation | Head Rotation |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `metaHumanHead_52shapekeys_01.fbx` | FBX | 8,127,180 | 251.07 ms | 4 | 29,835 | 59,426 | 51 | Supported | Supported |
| `reference_morph_head.glb` | GLB | 1,280 | 2.07 ms | 1 | 4 | 4 | 3 | Supported | Supported |
| `reference_static_head.obj` | OBJ | 146 | 1.49 ms | 1 | 4 | 4 | 0 | Not Supported (warns) | Supported |

- Plot: `experiments/plots/exp7_model_comparison.png`.

---

## Limitations

1. **Ground-Truth Availability**: Exact 3D landmark error (NME) and real-world head pose angular error require annotated external datasets (e.g., 300-VW or FaceWarehouse) or hardware IMU sensors, which are not bundled with the repository.
2. **Empty-Frame Benchmark Note**: Automated Exp 5 benchmarks ran headlessly without a live human subject; live human-subject sessions (Exp 1, Exp 6, live Exp 2/3) are supported interactively via the GUI and CLI recorder.
