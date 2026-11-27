# Custom Webcam Dataset Directory

This folder stores labeled webcam motion-capture telemetry sessions recorded by `SessionRecorder` (`src/facial_mocap/evaluation/recorder.py`) via either the GUI (**Record CSV**) or CLI (`python scripts/run_experiments.py --live-session <label>`).

Each session creates a timestamped subfolder containing:
- `metadata.json` — capture resolution, active smoothing algorithm, loaded 3D model, and lighting flags.
- `telemetry.csv` — per-frame monotonic timestamps, face detection flags, raw and smoothed head Euler angles (`yaw`, `pitch`, `roll`), raw and smoothed top blendshape scores, FPS, latency, and CPU/GPU/RAM utilization.
