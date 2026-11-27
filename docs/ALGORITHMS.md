# Algorithms & Mathematical Formulations

## 1. Facial Landmark & Blendshape Estimation

MediaPipe Face Landmarker combines a BlazeFace-style detector with a 3D face mesh regressor producing $L \in \mathbb{R}^{478 \times 3}$ normalized landmarks and a blendshape vector $\mathbf{b} \in [0, 1]^{51}$ representing ARKit-aligned facial action activations.

## 2. Rotation Representations & Coordinate System Transformation

### 2.1 SVD Orthonormalization
Given a raw $3 \times 3$ linear submatrix $M$ from MediaPipe's $4 \times 4$ transformation matrix, numerical drift is removed via Singular Value Decomposition:
$$M = U \Sigma V^\top, \quad R = U V^\top$$
If $\det(R) < 0$, the last column of $U$ is negated so $R \in SO(3)$.

### 2.2 Euler Angles & Quaternions
We decompose $R$ using intrinsic **YXZ** Euler angles $(\psi, \theta, \phi) = (\text{yaw}, \text{pitch}, \text{roll})$ and convert to unit quaternion $\mathbf{q} = [x, y, z, w]^\top \in \mathbb{S}^3$.

### 2.3 Camera-to-Model Coordinate Alignment
MediaPipe's camera space uses image-aligned axes; when the webcam feed is horizontally mirrored (`mirrored_input = True`), viewer-consistent model rotation maps:
$$\psi_{\text{model}} = \psi_{\text{cam}}, \quad \theta_{\text{model}} = -\theta_{\text{cam}}, \quad \phi_{\text{model}} = -\phi_{\text{cam}}$$
Configurable inversion flags $s_i \in \{-1, +1\}$, sensitivity $k_r$, offsets $\delta_i$, and safety limits $L_i$ yield:
$$a'_i = \operatorname{clip}(s_i \cdot k_r \cdot a_i + \delta_i,\; -L_i,\; +L_i)$$

## 3. Neutral Calibration

During calibration over $K$ frames, resting quaternions $\{\mathbf{q}_k\}_{k=1}^K$ are hemisphere-aligned ($\mathbf{q}_k \leftarrow -\mathbf{q}_k$ if $\mathbf{q}_k \cdot \mathbf{q}_1 < 0$) and averaged to obtain $\mathbf{q}_0$. Subsequent head orientation is computed in the calibrated reference frame:
$$\mathbf{q}_{\text{rel}} = \mathbf{q}_0^{-1} \otimes \mathbf{q}_{\text{curr}}$$
Resting blendshapes $\mathbf{b}_0$ are subtracted and re-normalized:
$$b'_j = \operatorname{clip}\!\left(\frac{b_j - b_{0,j}}{\max(0.2,\; 1 - b_{0,j})},\; 0,\; 1\right)$$

## 4. Linear Expression Retargeting

For each mapping rule $(s \to t)$ with deadzone $d$, gain $g$, global expression sensitivity $k_e$, and bounds $[w_{\min}, w_{\max}]$:
```text
function MAP_EXPRESSION(raw_val, d, g, k_e, w_min, w_max):
    if raw_val < d:
        return 0.0
    norm = (raw_val - d) / max(1e-5, 1.0 - d)
    return clamp(norm * g * k_e, w_min, w_max)
```

## 5. Temporal Motion Smoothing

### 5.1 Exponential Moving Average (EMA)
$$y_t = \alpha x_t + (1 - \alpha) y_{t-1}, \quad \alpha \in (0, 1]$$

### 5.2 One Euro Filter (Casiez et al., 2012)
Given sample period $\Delta t = t_k - t_{k-1}$, smoothing factor $\alpha(f_c, \Delta t) = \left(1 + \frac{1}{2\pi f_c \Delta t}\right)^{-1}$:
$$\dot{x}_k = \frac{x_k - y_{k-1}}{\Delta t}, \quad \hat{\dot{x}}_k = \alpha(f_{d}, \Delta t)\dot{x}_k + (1 - \alpha(f_{d}, \Delta t))\hat{\dot{x}}_{k-1}$$
$$f_c = f_{\min} + \beta \lvert \hat{\dot{x}}_k \rvert$$
$$y_k = \alpha(f_c, \Delta t) x_k + (1 - \alpha(f_c, \Delta t)) y_{k-1}$$

```text
function ONE_EURO_FILTER(x, t):
    dt = max(1e-4, t - t_prev)
    dx = (x - y_prev) / dt
    edx = lowpass(dx, alpha(d_cutoff, dt))
    cutoff = min_cutoff + beta * abs(edx)
    y = lowpass(x, alpha(cutoff, dt))
    return y
```

### 5.3 Quaternion SLERP
For two unit quaternions $\mathbf{q}_0, \mathbf{q}_1$ with dot product $c = \mathbf{q}_0 \cdot \mathbf{q}_1$ (flipped if $c < 0$ for shortest arc) and angle $\Omega = \arccos(c)$:
$$\operatorname{SLERP}(\mathbf{q}_0, \mathbf{q}_1, t) = \frac{\sin((1 - t)\Omega)}{\sin\Omega}\mathbf{q}_0 + \frac{\sin(t\Omega)}{\sin\Omega}\mathbf{q}_1$$
In adaptive mode, $t = \alpha(f_{\min} + 10 \beta \omega, \Delta t)$ is driven by angular velocity $\omega = \Omega / \Delta t$.

## 6. Morph Target Interpolation & Dynamic Normals

For each mesh with rest positions $V_0 \in \mathbb{R}^{N \times 3}$ and $K$ blendshape delta fields $\{\Delta V_k\}_{k=1}^K$:
$$V(\mathbf{w}) = V_0 + \sum_{k=1}^{K} w_k \Delta V_k$$
Because the MetaHuman FBX shape geometries contain zero normal deltas, smooth area-weighted vertex normals are recomputed on every animated frame by accumulating face cross products $(\mathbf{v}_1 - \mathbf{v}_0) \times (\mathbf{v}_2 - \mathbf{v}_0)$ onto incident vertices and normalizing.
