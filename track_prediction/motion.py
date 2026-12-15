"""Causal motion estimates. All times are in seconds and distances in metres."""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .geometry import Scene, project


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
    xy_m: np.ndarray
    velocity_mps: np.ndarray | None

    @property
    def speed_kmh(self):
        if self.velocity_mps is None:
            return None
        return float(np.linalg.norm(self.velocity_mps) * 3.6)

    def predict(self, horizon_s: float):
        if self.velocity_mps is None:
            return None
        return self.xy_m + self.velocity_mps * horizon_s


class MotionEstimator:
    """Fit a line to each vehicle's recent positions using actual timestamps."""

    def __init__(self, scene: Scene, window_s=0.6, max_gap_s=0.35):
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
            return None

        if prev is not None and t - prev > self.max_gap_s:
            history.clear()
        if not history:
            self._segments[key] = self._segments.get(key, 0) + 1
        position = project(self.scene.h, uv)
        history.append((t, position))
        while t - history[0][0] > self.window_s + 1e-9:
            history.popleft()

        velocity = None
        if len(history) >= 3 and t - history[0][0] >= 0.2 - 1e-9:
            times, positions = zip(*history)
            dt = np.asarray(times) - np.mean(times)
            velocity = dt @ np.asarray(positions) / (dt @ dt)
        return State(obs, self._segments[key], position, velocity)
