"""CSV interchange and retrospective comparison with later observations."""

import csv
from bisect import bisect_left
from collections import defaultdict
from dataclasses import astuple, fields
from pathlib import Path

import numpy as np

from .motion import Observation, State


def read_tracks(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            try:
                yield Observation(
                    float(row["time_s"]), (row["vehicle_id"] or "").strip(),
                    float(row["u_px"]), float(row["v_px"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path} 第 {reader.line_num} 行轨迹数据无效，{exc}") from exc


def save_tracks(path: Path, observations):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([f.name for f in fields(Observation)])
        writer.writerows(astuple(obs) for obs in observations)


def _position_at(times, segment, target):
    """Interpolate inside one uninterrupted segment. Never extrapolate labels."""
    j = bisect_left(times, target - 1e-8)
    if j == len(times):
        return None
    if abs(times[j] - target) < 1e-8:
        return segment[j].xy_m
    if j == 0:
        return None
    ratio = (target - times[j-1]) / (times[j] - times[j-1])
    return (1-ratio) * segment[j-1].xy_m + ratio * segment[j].xy_m


def write_reports(folder: Path, states: list[State], horizons, limit_kmh):
    if not states:
        raise ValueError("没有位于标定范围内的观测，请检查场景、车辆位置与原图尺寸。")
    folder.mkdir(parents=True, exist_ok=True)
    segments = defaultdict(list)
    include_zone = any(s.zone for s in states)
    suffix = ["zone"] if include_zone else []
    with (folder / "states.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "vehicle_id", "segment", "x_m", "y_m",
                         "vx_mps", "vy_mps", "speed_kmh", "over_limit",
                         "ax_mps2", "ay_mps2", "filtered_x_m", "filtered_y_m", *suffix])
        for s in states:
            obs, speed = s.observation, s.speed_kmh
            segments[obs.vehicle_id, s.segment].append(s)
            over = s.is_over_limit(limit_kmh)
            vel = (None, None) if s.velocity_mps is None else s.velocity_mps
            acc = (None, None) if s.acceleration_mps2 is None else s.acceleration_mps2
            filtered = (None, None) if s.filtered_xy_m is None else s.filtered_xy_m
            writer.writerow([obs.time_s, obs.vehicle_id, s.segment, *s.xy_m, *vel, speed,
                             None if over is None else int(over), *acc, *filtered,
                             *([s.zone] if include_zone else [])])

    errors = defaultdict(list)
    with (folder / "forecasts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "vehicle_id", "segment", "horizon_s", "target_s",
                         "pred_x_m", "pred_y_m", "observed_x_m", "observed_y_m", "error_m", *suffix])
        for (key, number), segment in segments.items():
            times = [s.observation.time_s for s in segment]
            for t, s in zip(times, segment):
                if s.velocity_mps is None:
                    continue
                for horizon in horizons:
                    pred = s.predict(horizon)
                    target = t + horizon
                    observed = _position_at(times, segment, target)
                    error = None
                    if observed is not None:
                        error = float(np.linalg.norm(pred - observed))
                        errors[horizon].append(error)
                    ref = (None, None) if observed is None else observed
                    writer.writerow([t, key, number, horizon, target, *pred, *ref, error,
                                     *([s.zone] if include_zone else [])])

    print(f"已保存 {len(states)} 条路面观测，输出目录 {folder}")
    for horizon in horizons:
        values = errors[horizon]
        mean = f"{np.mean(values):.3f} m" if values else "无可比观测"
        print(f"预测 {horizon:g} s，平均终点偏差 {mean}，有效样本 {len(values)}")
