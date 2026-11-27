"""Unit tests for NoOp, EMA, One Euro Filter, Quaternion SLERP, and MotionSmoother."""

import numpy as np

from facial_mocap.core.geometry import euler_deg_to_quaternion
from facial_mocap.core.smoothing import (
    EMAFilter,
    MotionSmoother,
    NoOpFilter,
    OneEuroFilter,
    QuaternionSlerpFilter,
)


def test_smoothing_reduces_static_jitter():
    rng = np.random.default_rng(7)
    noisy = 0.5 + rng.normal(0.0, 0.05, size=100)
    ts = np.arange(100) / 30.0

    raw_out = [NoOpFilter().filter(v, t) for v, t in zip(noisy, ts)]
    ema = EMAFilter(alpha=0.25)
    ema_out = [ema.filter(v, t) for v, t in zip(noisy, ts)]
    oe = OneEuroFilter(min_cutoff=1.0, beta=0.02, d_cutoff=1.0)
    oe_out = [oe.filter(v, t) for v, t in zip(noisy, ts)]

    assert np.std(ema_out[10:]) < np.std(raw_out[10:])
    assert np.std(oe_out[10:]) < np.std(raw_out[10:])


def test_one_euro_tracks_fast_step_without_overshoot():
    oe = OneEuroFilter(min_cutoff=1.2, beta=0.1, d_cutoff=1.0)
    vals = [0.0] * 30 + [1.0] * 30
    out = [oe.filter(v, i / 30.0) for i, v in enumerate(vals)]
    assert out[-1] > 0.98
    assert max(out) <= 1.0001


def test_motion_smoother_runtime_switch():
    smoother = MotionSmoother(algorithm="one_euro")
    q = euler_deg_to_quaternion(15.0, 5.0, 0.0)
    w = smoother.smooth_expressions({"jawOpen": 0.6, "eyeBlinkLeft": 1.2}, 0.1)
    assert 0.0 <= w["jawOpen"] <= 1.0
    assert w["eyeBlinkLeft"] == 1.0

    smoother.configure(algorithm="ema", ema_alpha=0.4)
    q_s = smoother.smooth_quaternion(q, 0.2)
    assert np.isclose(np.linalg.norm(q_s), 1.0)
    assert isinstance(QuaternionSlerpFilter(mode="ema").filter(q, 0.1), np.ndarray)
