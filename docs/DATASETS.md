# Datasets & Recording Policy

## 1. Public Research & Benchmark Datasets

Public datasets are documented for reference and offline evaluation only and are **not downloaded automatically**. Users must review each dataset's access rules and license before requesting or downloading data.

| Dataset | Purpose in Project | Approximate Size | Access & Licensing Notes | Link |
|---|---|---|---|---|
| **300-VW** (300 Videos in the Wild) | Evaluating 2D/3D facial landmark tracking stability across head movement, occlusion, and varying illumination. | ~14 GB (video frames + `.pts` annotations) | Academic/research registration required via iBUG Imperial College London; non-commercial research license. | https://ibug.doc.ic.ac.uk/resources/300-VW/ |
| **BP4D-Spontaneous** | Spontaneous facial expression analysis and Facial Action Coding System (FACS AU) evaluation. | ~30+ GB (3D + 2D sequences) | Restricted access; requires signed End User License Agreement (EULA) submitted to Binghamton University. | https://www.cs.binghamton.edu/~lijun/Research/3DFE/3DFE_Analysis.html |
| **FaceWarehouse** | Understanding 3D facial geometry and blendshape expression basis across identities (150 subjects). | ~6 GB | Academic request / research-only usage per Cao et al. (2014), IEEE TVCG. | https://doi.org/10.1109/TVCG.2013.249 |

## 2. Custom Webcam Dataset (`experiments/datasets/custom_webcam/`)

For functional prototyping and hardware benchmarking without restricted third-party data, the application includes a built-in `SessionRecorder` (`src/facial_mocap/evaluation/recorder.py`) and CLI (`scripts/run_experiments.py --live-session <label>`).

### Recorded Directory Layout

```text
experiments/datasets/custom_webcam/
└── YYYYMMDD_HHMMSS_<label>/
    ├── metadata.json    # Resolution, smoothing algorithm, active 3D model, lighting flags
    └── telemetry.csv    # Per-frame timestamps, raw/smoothed Euler angles, blendshapes, FPS, latency, CPU/GPU/RAM
```

### Recommended Session Labels
- `neutral` — forward-facing resting expression
- `smiling` — symmetric & asymmetric smile activations
- `blinking` — intentional left, right, and bilateral blinks
- `mouth_opening` — jaw open and lip pucker sequences
- `eyebrow_raising` — brow inner-up and brow-down movements
- `head_rotation` — yaw and pitch sweeps
- `head_tilting` — roll sweeps
- `low_light` / `uneven_light` — illumination stress tests (with and without CLAHE)
