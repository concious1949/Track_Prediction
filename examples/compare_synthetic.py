"""Run from the repository root with python -m examples.compare_synthetic."""

import csv
from pathlib import Path

import numpy as np

from track_prediction.geometry import Scene
from track_prediction.motion import MotionEstimator, Observation
from track_prediction.reports import read_tracks, write_reports


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "synthetic_comparison"
HORIZONS = (0.5, 1.0, 2.0)
LIMIT = 50.0


def truth(key, t, offset):
    """Road position and instantaneous speed, independent of the estimator."""
    if key == "A":
        return np.array([2.5, offset + 10*t]), 36.0
    return np.array([7.5, offset + 16*t - t*t]), 3.6 * (16 - 2*t)


def noisy_track(key, noise):
    # Same perspective camera, time grid and 5 m inset as the original noise test.
    for i, (du, dv) in enumerate(noise):
        t = i / 30
        (x, y), _ = truth(key, t, 5)
        scale = 1 + y / 20
        yield Observation(t, key, 640 + 100*(x-5)/scale + du, 60 + 600/scale + dv)


def estimate(scene, model, kalman, observations):
    estimator = MotionEstimator(scene, model=model, kalman=kalman)
    for obs in observations:
        state = estimator.update(obs)
        if state is None:
            raise ValueError(f"合成观测越界，无法按相同时刻比较 {obs}")
        yield state


def score(method, key, states, sigma=None):
    # For the noise trials keep the original 0.6 s warm-up. For the two CSV
    # tracks include every speed, starting at 0.2 s, including filter startup.
    offset = 0 if sigma is None else 5
    errors = []
    endpoints = {h: [] for h in HORIZONS}
    fp = fn = 0
    for s in states:
        t = s.observation.time_s
        if s.observation.vehicle_id != key or t < (0.2 if sigma is None else 0.6):
            continue
        _, speed = truth(key, t, offset)
        errors.append(abs(s.speed_kmh - speed))
        over = s.is_over_limit(LIMIT)
        fp += int(over and speed <= LIMIT)
        fn += int(not over and speed > LIMIT)
        for h in HORIZONS:
            if t + h <= 4 + 1e-9:
                xy, _ = truth(key, t + h, offset)
                endpoints[h].append(np.linalg.norm(s.predict(h) - xy))
    row = dict(method=method, vehicle=key, source="csv" if sigma is None else "30fps",
               sigma_px=sigma, n=len(errors), speed_mae_kmh=np.mean(errors),
               speed_p95_kmh=np.percentile(errors, 95), false_positive=fp, false_negative=fn)
    for h, values in endpoints.items():
        row[f"n_{h:g}s"] = len(values)
        row[f"mean_error_{h:g}s_m"] = np.mean(values)
    return row


def main():
    scene = Scene.load(ROOT / "examples/scene.json")
    tracks = list(read_tracks(ROOT / "examples/tracks.csv"))
    delta = np.random.default_rng(2026).normal(size=(40, 121, 2))
    rows = []
    for model in ("cv", "ca"):
        for kalman in (False, True):
            method = model + ("_kalman" if kalman else "")
            states = list(estimate(scene, model, kalman, tracks))
            write_reports(OUT / method, states, HORIZONS, LIMIT)
            for key in ("A", "B"):
                rows.append(score(method, key, states))
                for sigma in (0, 0.5, 1):
                    # Independent trials start with a fresh estimator. All methods
                    # see exactly the same per-frame perturbations.
                    samples = (s for noise in delta * sigma
                               for s in estimate(scene, model, kalman, noisy_track(key, noise)))
                    rows.append(score(method, key, samples, sigma))

    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"按理论轨迹计算的误差已保存到 {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
