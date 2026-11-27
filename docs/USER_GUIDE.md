# User Guide

## 1. Installation & Environment Verification

1. Install Python 3.11 and project dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Verify libraries, MediaPipe task bundle, GPU, OpenGL 3.3 Core, and webcam:
   ```powershell
   python scripts/verify_environment.py
   ```

## 2. Launching the Desktop Application

```powershell
python main.py
```

The main window opens with four panels:
- **Left**: Webcam Feed & Tracking Preview
- **Center**: 3D Head Viewport (OpenGL 3.3)
- **Right**: Tracking, Retargeting, Smoothing, Model, and Recording Controls
- **Bottom**: Performance Monitor and Live Event Log

## 3. Initializing the Webcam & Starting Capture

1. In the **Webcam Feed & Tracking** panel, choose:
   - **Cam**: Camera index (`0` by default for the laptop's built-in webcam).
   - **Res**: `640 x 480` (lowest latency) or `1280 x 720`.
   - **Rate**: `15`, `30`, or `60` FPS.
   - **Mirror**: Keep checked for natural mirror-like feedback.
   - **Landmarks**: Toggle facial mesh and anatomical region overlays.
   - **CLAHE Light**: Enable adaptive luminance enhancement in dim or uneven lighting.
2. Click **Start** in **Tracking Controls** to begin live capture and retargeting.
3. Use **Pause** to temporarily freeze tracking while keeping the webcam open, or **Stop** to release the webcam.

## 4. Loading & Inspecting a 3D Head Model

1. `metaHumanHead_52shapekeys_01.fbx` is loaded automatically on startup.
2. To load another model, click **Load 3D Model...** and choose a `.fbx`, `.glb`, `.gltf`, or `.obj` file.
3. Click **Model Report** to inspect vertex/triangle counts, materials, textures, skeleton bones, all detected morph targets, and compatibility warnings.
   - If a model lacks morph targets and facial rigging (such as a static `.obj` mesh), a clear warning banner is displayed while head rotation remains active.
4. Viewport controls:
   - **Left-drag**: Orbit camera around the head.
   - **Right-drag**: Pan camera.
   - **Mouse wheel / Zoom +, Zoom -**: Adjust distance.
   - **Shading**: Switch between `Studio Skin`, `Clay`, and `Wireframe`.
   - **Reset View**: Restore front-facing camera framing.

## 5. Neutral Calibration

1. Look directly at the webcam with a relaxed, neutral facial expression.
2. Click **Recalibrate Neutral**. The application averages 10 tracked frames to capture your neutral head orientation and resting expression baseline.
3. Click **Reset Calib** at any time to clear the calibration reference.

## 6. Configuring Smoothing & Retargeting

- **Smoothing Algorithm**: Switch live between `One Euro Filter (Adaptive)`, `Exponential Moving Avg (EMA)`, and `None (Raw Signal)`, and tune `EMA Alpha`, `1€ Min Cutoff`, `1€ Beta`, and `SLERP Alpha`.
- **Retargeting**: Toggle `Enable Facial Expressions`, `Enable Head Rotation`, `Mirror Expressions (L/R)`, sensitivity multipliers, and `Inv Yaw / Inv Pitch / Inv Roll`.

## 7. Saving Experimental Telemetry & Running Benchmarks

- **From the GUI**: Choose a session label (`neutral`, `smiling`, `blinking`, etc.) under **Session Telemetry Recording** and click **Record CSV**. Telemetry is saved under `experiments/datasets/custom_webcam/<timestamp>_<label>/telemetry.csv`.
- **From the CLI**:
  - Run automated benchmarks: `python scripts/run_experiments.py --automated`
  - Record a timed live session: `python scripts/run_experiments.py --live-session smiling --duration 10`
