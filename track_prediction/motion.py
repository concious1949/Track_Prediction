"""Causal motion estimates. All times are in seconds and distances in metres."""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .geometry import Scene, project
from .kalman import RoadKalman, measurement_covariance

TIME_EPS_S = 1e-9
# Allow for five-decimal pixel rounding, amplified by the quadratic fit.
SPEED_EPS_KMH = 1e-4


@dataclass(frozen=True)
class Observation:
    """One estimated ground contact point, expressed in original image pixels."""

    time_s: float
    vehicle_id: str
    u_px: float
    v_px: float

    def __post_init__(self):
        if not self.vehicle_id or not all(map(isfinite, (self.time_s, self.u_px, self.v_px))):
            raise ValueError("观测需要车辆 ID、有效时间戳与有限像素坐标。")


@dataclass(frozen=True)
class State:
    observation: Observation
    segment: int
    xy_m: np.ndarray  # Always the original projected observation, also used for scoring.
    velocity_mps: np.ndarray | None
    acceleration_mps2: np.ndarray | None = None
    filtered_xy_m: np.ndarray | None = None
    zone: str = ""  # local road coordinates, set by the multi-car pipeline

    @property
    def position_m(self):
        return self.xy_m if self.filtered_xy_m is None else self.filtered_xy_m

    @property
    def speed_kmh(self):
        if self.velocity_mps is None:
            return None
        return float(np.linalg.norm(self.velocity_mps) * 3.6)

    def is_over_limit(self, limit_kmh: float | None) -> bool | None:
        speed = self.speed_kmh
        if speed is None or limit_kmh is None:
            return None
        return speed > limit_kmh + SPEED_EPS_KMH

    def predict(self, horizon_s: float):
        if self.velocity_mps is None:
            return None
        future = self.position_m + self.velocity_mps * horizon_s
        if self.acceleration_mps2 is not None:
            future += 0.5 * self.acceleration_mps2 * horizon_s**2
        return future


def _fit_window(history, ca):
    times, positions = zip(*history)
    if ca:
        # Center at the newest observation: the fitted slope is velocity NOW.
        dt = np.asarray(times) - times[-1]
        design = np.column_stack((np.ones_like(dt), dt, 0.5 * dt**2))
        coeff, _, rank, _ = np.linalg.lstsq(design, positions, rcond=None)
        if rank < 3:
            return None, None
        return coeff[1], coeff[2]
    dt = np.asarray(times) - np.mean(times)
    return dt @ np.asarray(positions) / (dt @ dt), None


class MotionEstimator:
    """Causal CV or CA estimates, using a rolling fit or a per-segment Kalman filter."""

    def __init__(self, scene: Scene, window_s=0.6, max_gap_s=0.35, *,
                 model="cv", kalman=False):
        if model not in ("cv", "ca"):
            raise ValueError("运动模型应为 cv 或 ca。")
        self.ca = model == "ca"
        self.kalman = kalman
        self._filters = {}
        self.scene = scene
        self.window_s = window_s
        self.max_gap_s = max_gap_s
        self._last = {}
        self._history = {}
        self._segments = {}

    def update(self, obs: Observation) -> State | None:
        key, t = obs.vehicle_id, obs.time_s
        prev = self._last.get(key)
        if prev is not None and t <= prev:
            raise ValueError(f"车辆 {key} 时间戳没有严格递增，出错时间 {t} s。")
        self._last[key] = t
        history = self._history.setdefault(key, deque())
        uv = (obs.u_px, obs.v_px)
        if not self.scene.contains(uv):
            history.clear()
            self._filters.pop(key, None)
            return None

        if prev is not None and t - prev > self.max_gap_s + TIME_EPS_S:
            history.clear()
        position = project(self.scene.h, uv)
        if not history:
            self._segments[key] = self._segments.get(key, 0) + 1
        if self.kalman:
            r = measurement_covariance(self.scene.h, uv, position)
            if not history:
                self._filters[key] = RoadKalman(position, r, self.ca)
            else:
                self._filters[key].update(t - prev, position, r)

        history.append((t, position))
        while t - history[0][0] > self.window_s + TIME_EPS_S:
            history.popleft()

        ready = len(history) >= 3 and t - history[0][0] >= 0.2 - TIME_EPS_S
        velocity = acceleration = filtered = None
        if self.kalman:
            # Snapshot the estimate so later updates cannot alter past forecasts.
            x = self._filters[key].x.copy()
            filtered = x[:2]
            if ready:
                velocity = x[2:4]
                acceleration = x[4:] if self.ca else None
        elif ready:
            velocity, acceleration = _fit_window(history, self.ca)
        return State(obs, self._segments[key], position, velocity, acceleration, filtered)
