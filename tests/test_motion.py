"""Run from the project root with python -m unittest discover -s tests."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from track_prediction.cli import parser, run
from track_prediction.geometry import Scene, project
from track_prediction.kalman import measurement_covariance
from track_prediction.motion import MotionEstimator, Observation, State
from track_prediction.reports import read_tracks


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SCENE = Scene.load(EXAMPLES / "scene.json")
MODES = (("cv", False), ("cv", True), ("ca", False), ("ca", True))


def obs(t, x, y, key="A"):
    scale = 1 + y / 20
    return Observation(t, key, 640 + 100*(x-5)/scale, 60 + 600/scale)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class MotionTests(unittest.TestCase):
    def test_gap_boundary_and_reset(self):
        for model, kalman in MODES:
            with self.subTest(model=model, kalman=kalman):
                m = MotionEstimator(SCENE, model=model, kalman=kalman)
                for t in (0.1, 0.2, 0.3, 0.65, 1.0, 1.35):
                    self.assertEqual(m.update(obs(t, 2, 5 + 10*t)).segment, 1)
                new = m.update(obs(1.70001, 8, 40))
                self.assertEqual(new.segment, 2)
                self.assertIsNone(new.speed_kmh)
                np.testing.assert_allclose(new.position_m, [8, 40])
                for t in (1.81, 1.93):
                    still = m.update(obs(t, 8, 40))
                self.assertAlmostEqual(still.speed_kmh, 0)
                self.assertIsNone(m.update(obs(2, 12, 10)))
                back = m.update(obs(2.1, 5, 9))
                self.assertEqual(back.segment, 3)
                self.assertIsNone(back.predict(1))
                np.testing.assert_allclose(back.position_m, [5, 9])
                with self.assertRaises(ValueError):
                    m.update(obs(2.1, 1, 1))

    def test_threshold(self):
        point = obs(0, 5, 15)
        self.assertIsNone(State(point, 1, np.zeros(2), None).is_over_limit(36))
        for speed, expected in ((35.999, False), (36 + 1e-12, False), (36.001, True)):
            s = State(point, 1, np.zeros(2), np.array([0, speed/3.6]))
            self.assertIs(s.is_over_limit(36), expected)
            self.assertIsNone(s.is_over_limit(None))

    def test_quadratic_motion_irregular_frames(self):
        def position(t):
            return np.array([2 + 0.5*t*t, 5 + 12*t - t*t])

        m = MotionEstimator(SCENE, model="ca")
        for t in (0, 0.06, 0.15, 0.21, 0.4, 0.51, 0.72, 0.89):
            s = m.update(obs(t, *position(t)))
            if t < 0.2:
                self.assertIsNone(s.speed_kmh)
                continue
            np.testing.assert_allclose(s.velocity_mps, [t, 12 - 2*t], atol=1e-9)
            np.testing.assert_allclose(s.acceleration_mps2, [1, -2], atol=1e-9)
            for h in (0.5, 1, 2):
                np.testing.assert_allclose(s.predict(h), position(t+h), atol=1e-9)

    def test_filter_per_vehicle_and_immutable_forecasts(self):
        for model in ("cv", "ca"):
            both = MotionEstimator(SCENE, model=model, kalman=True)
            single = MotionEstimator(SCENE, model=model, kalman=True)
            for i, t in enumerate((0, 0.09, 0.22, 0.3, 0.49, 0.62, 0.8)):
                a = obs(t, 3, 4 + 9*t + 0.02*(-1)**i)
                current = both.update(a)
                reference = single.update(a)
                both.update(obs(t, 6, 50 - 13*t, "B"))
                self.assertIsNotNone(current.filtered_xy_m)
                np.testing.assert_allclose(current.position_m, reference.position_m)
                if i == 2:
                    early, prediction = current, current.predict(1).copy()
                if i >= 2:
                    np.testing.assert_allclose(current.predict(1), reference.predict(1))
                    current.predict(2)
            np.testing.assert_array_equal(early.predict(1), prediction)

    def test_projection_uncertainty(self):
        variances = []
        for y in (5, 45):
            o = obs(0, 5, y)
            uv = np.array([o.u_px, o.v_px])
            r = measurement_covariance(SCENE.h, uv, np.array([5, y]))
            step = 1e-3 * np.eye(2)
            jac = (project(SCENE.h, uv + step) - project(SCENE.h, uv - step)).T / 2e-3
            np.testing.assert_allclose(r, jac @ jac.T, atol=1e-10)
            variances.append(r[1, 1])
        self.assertGreater(variances[1], variances[0])

    def test_filter_reduces_noisy_ca_error(self):
        noise = np.random.default_rng(2026).normal(size=(121, 2))
        errors = []
        for kalman in (False, True):
            m = MotionEstimator(SCENE, model="ca", kalman=kalman)
            estimates = []
            for i, (du, dv) in enumerate(noise):
                t = i / 30
                o = obs(t, 7.5, 5 + 16*t - t*t)
                s = m.update(Observation(t, "B", o.u_px + du, o.v_px + dv))
                if t >= 0.6:
                    estimates.append(abs(s.speed_kmh - 3.6*(16 - 2*t)))
            errors.append(np.mean(estimates))
        self.assertLess(errors[1], errors[0])

    def test_cli_reports_use_the_same_raw_reference(self):
        tracks = EXAMPLES / "tracks.csv"
        raw = {(o.vehicle_id, round(o.time_s, 6)): project(SCENE.h, (o.u_px, o.v_px))
               for o in read_tracks(tracks)}
        with tempfile.TemporaryDirectory() as tmp:
            for model, kalman in MODES:
                with self.subTest(model=model, kalman=kalman):
                    args = ["analyze", "--scene", str(EXAMPLES / "scene.json"),
                            "--tracks", str(tracks), "--limit", "36", "--out", tmp]
                    if model == "ca":
                        args.extend(["--model", model])
                    if kalman:
                        args.append("--kalman")
                    with redirect_stdout(io.StringIO()):
                        run(parser().parse_args(args))
                    states = rows(Path(tmp) / "states.csv")
                    self.assertEqual(len(states), 82)
                    a = [s for s in states if s["vehicle_id"] == "A" and s["speed_kmh"]]
                    self.assertEqual([s["over_limit"] for s in a], ["0"] * 39)
                    self.assertEqual(bool(a[-1]["filtered_y_m"]), kalman)
                    self.assertEqual(bool(a[-1]["ay_mps2"]), model == "ca")
                    forecasts = rows(Path(tmp) / "forecasts.csv")
                    self.assertEqual(len(forecasts), 234)
                    self.assertEqual(sum(bool(f["error_m"]) for f in forecasts), 164)
                    for f in forecasts:
                        target = (f["vehicle_id"], round(float(f["target_s"]), 6))
                        if target not in raw:
                            self.assertEqual(f["error_m"], "")
                            continue
                        xy = [float(f["observed_x_m"]), float(f["observed_y_m"])]
                        np.testing.assert_allclose(xy, raw[target], atol=1e-10, rtol=0)
                        if model == "ca":
                            bound = 0.001 if not kalman else 0.2
                            if float(f["time_s"]) >= 1:
                                self.assertLess(float(f["error_m"]), bound)


if __name__ == "__main__":
    unittest.main()
