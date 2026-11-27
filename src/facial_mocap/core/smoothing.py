"""Temporal motion smoothing algorithms: NoOp, Exponential Moving Average, One Euro Filter, and Quaternion SLERP."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from facial_mocap.core.geometry import (
    normalize_quaternion,
    quaternion_angle_deg,
    slerp_quaternion,
)


class BaseScalarFilter(ABC):
    """Interface for causal real-time 1D signal filters."""

    @abstractmethod
    def filter(self, value: float, timestamp: float) -> float:
        """Filter incoming value at monotonic timestamp (seconds)."""

    @abstractmethod
    def reset(self) -> None:
        """Clear filter history."""


class NoOpFilter(BaseScalarFilter):
    """Pass-through filter (raw signal, zero latency)."""

    def filter(self, value: float, timestamp: float) -> float:
        return float(value)

    def reset(self) -> None:
        pass


class EMAFilter(BaseScalarFilter):
    """Exponential Moving Average filter: y_t = alpha * x_t + (1 - alpha) * y_{t-1}."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(np.clip(alpha, 0.01, 1.0))
        self._prev: float | None = None

    def filter(self, value: float, timestamp: float) -> float:
        x = float(value)
        if self._prev is None:
            self._prev = x
            return x
        y = self.alpha * x + (1.0 - self.alpha) * self._prev
        self._prev = y
        return y

    def reset(self) -> None:
        self._prev = None


class _LowPassFilter:
    def __init__(self) -> None:
        self._y_prev: float | None = None

    def filter(self, value: float, alpha: float) -> float:
        if self._y_prev is None:
            self._y_prev = value
            return value
        y = alpha * value + (1.0 - alpha) * self._y_prev
        self._y_prev = y
        return y

    @property
    def last_value(self) -> float | None:
        return self._y_prev

    def reset(self) -> None:
        self._y_prev = None


class OneEuroFilter(BaseScalarFilter):
    """One Euro adaptive low-pass filter (Casiez, Roussel, and Vogel, CHI 2012).

    Reduces jitter at low speeds while minimizing lag during rapid facial movements.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.8,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = max(1e-4, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-4, float(d_cutoff))
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._prev_ts: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, value: float, timestamp: float) -> float:
        x = float(value)
        if self._prev_ts is None:
            self._prev_ts = float(timestamp)
            self._dx_filter.filter(0.0, 1.0)
            return self._x_filter.filter(x, 1.0)

        dt = max(1e-4, float(timestamp) - self._prev_ts)
        self._prev_ts = float(timestamp)

        prev_x = self._x_filter.last_value
        dx = 0.0 if prev_x is None else (x - prev_x) / dt
        edx = self._dx_filter.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter.filter(x, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._prev_ts = None


class QuaternionSlerpFilter:
    """Rotational smoothing using fixed-factor or One-Euro-adaptive Quaternion SLERP."""

    def __init__(
        self,
        mode: str = "one_euro",
        alpha: float = 0.35,
        min_cutoff: float = 1.0,
        beta: float = 0.8,
    ) -> None:
        self.mode = mode
        self.alpha = float(np.clip(alpha, 0.01, 1.0))
        self.min_cutoff = max(1e-4, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self._prev_q: np.ndarray | None = None
        self._prev_ts: float | None = None

    def filter(self, q: np.ndarray, timestamp: float) -> np.ndarray:
        qn = normalize_quaternion(q)
        if self._prev_q is None or self.mode == "none":
            self._prev_q = qn
            self._prev_ts = float(timestamp)
            return qn

        dt = max(1e-4, float(timestamp) - (self._prev_ts or float(timestamp)))
        self._prev_ts = float(timestamp)

        if self.mode == "ema":
            t = self.alpha
        else:
            # Speed-adaptive SLERP factor driven by angular velocity (deg/s -> rad/s)
            ang_deg = quaternion_angle_deg(self._prev_q, qn)
            ang_speed = math.radians(ang_deg) / dt
            cutoff = self.min_cutoff + self.beta * ang_speed * 10.0
            tau = 1.0 / (2.0 * math.pi * cutoff)
            t = 1.0 / (1.0 + tau / dt)

        out = slerp_quaternion(self._prev_q, qn, t)
        self._prev_q = out
        return out

    def reset(self) -> None:
        self._prev_q = None
        self._prev_ts = None


class MotionSmoother:
    """Manages temporal smoothing across all blendshape channels and head quaternion."""

    def __init__(
        self,
        algorithm: str = "one_euro",
        ema_alpha: float = 0.35,
        one_euro_min_cutoff: float = 1.2,
        one_euro_beta: float = 0.05,
        one_euro_d_cutoff: float = 1.0,
        rotation_slerp_alpha: float = 0.35,
    ) -> None:
        self.algorithm = algorithm
        self.ema_alpha = ema_alpha
        self.one_euro_min_cutoff = one_euro_min_cutoff
        self.one_euro_beta = one_euro_beta
        self.one_euro_d_cutoff = one_euro_d_cutoff
        self.rotation_slerp_alpha = rotation_slerp_alpha

        self._scalar_filters: dict[str, BaseScalarFilter] = {}
        self._rot_filter = self._build_rot_filter()

    def _build_scalar_filter(self) -> BaseScalarFilter:
        if self.algorithm == "none":
            return NoOpFilter()
        if self.algorithm == "ema":
            return EMAFilter(alpha=self.ema_alpha)
        return OneEuroFilter(
            min_cutoff=self.one_euro_min_cutoff,
            beta=self.one_euro_beta,
            d_cutoff=self.one_euro_d_cutoff,
        )

    def _build_rot_filter(self) -> QuaternionSlerpFilter:
        return QuaternionSlerpFilter(
            mode=self.algorithm,
            alpha=self.rotation_slerp_alpha,
            min_cutoff=self.one_euro_min_cutoff,
            beta=self.one_euro_beta,
        )

    def configure(
        self,
        algorithm: str | None = None,
        ema_alpha: float | None = None,
        one_euro_min_cutoff: float | None = None,
        one_euro_beta: float | None = None,
        one_euro_d_cutoff: float | None = None,
        rotation_slerp_alpha: float | None = None,
    ) -> None:
        """Update smoothing parameters and rebuild channel filters cleanly."""
        if algorithm is not None:
            self.algorithm = algorithm
        if ema_alpha is not None:
            self.ema_alpha = ema_alpha
        if one_euro_min_cutoff is not None:
            self.one_euro_min_cutoff = one_euro_min_cutoff
        if one_euro_beta is not None:
            self.one_euro_beta = one_euro_beta
        if one_euro_d_cutoff is not None:
            self.one_euro_d_cutoff = one_euro_d_cutoff
        if rotation_slerp_alpha is not None:
            self.rotation_slerp_alpha = rotation_slerp_alpha
        self.reset()

    def smooth_expressions(self, weights: dict[str, float], timestamp: float) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in weights.items():
            flt = self._scalar_filters.get(k)
            if flt is None:
                flt = self._build_scalar_filter()
                self._scalar_filters[k] = flt
            out[k] = float(np.clip(flt.filter(v, timestamp), 0.0, 1.0))
        return out

    def smooth_quaternion(self, q: np.ndarray, timestamp: float) -> np.ndarray:
        return self._rot_filter.filter(q, timestamp)

    def reset(self) -> None:
        self._scalar_filters.clear()
        self._rot_filter = self._build_rot_filter()
