"""Sanity checks for saved forecasts and the synchronized road projection."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from examples.compare_trackers import write_csv
    from examples.showcase import CASES, geometry, match_sample, read_states
    from track_prediction.geometry import project


@unittest.skipUnless(VIDEO, "requires video extras")
class ShowcaseTests(unittest.TestCase):
    def test_connector_uses_common_observation_for_every_case(self):
        origins = {0.: 0, .5: 1}
        target = {(1, "13", "main"): (0., 0.)}
        data = dict(vehicle_id="13", time_s="0", target_s=".5", zone="main", horizon_s=".5")
        runs = []
        for n, case in enumerate(CASES):
            runs.append([{"13": dict(z=1, s=2, v=40, f={"0.5": (n, 0)})},
                         {"13": dict(z=1, s=2, p=(100, 100))}])
            data[case+"_m"] = str(n)
        s = match_sample(data, runs, origins, target)
        self.assertEqual(s["e"], list(range(16)))
        self.assertEqual((s["i"], s["j"], s["ref"]), (0, 1, (0, 0)))
        data["tap_ca_kf_m"] = "14.9"
        with self.assertRaises(ValueError):
            match_sample(data, runs, origins, target)
        data["tap_ca_kf_m"] = "15"
        runs[-1][1]["13"]["s"] = 3
        with self.assertRaises(ValueError):
            match_sample(data, runs, origins, target)

    def test_speed_and_forecast_are_loaded_at_issuance(self):
        with TemporaryDirectory() as tmp:
            grid = Path(tmp)
            for case in CASES:
                dest = grid.joinpath(*case.split("_", 1))
                dest.mkdir(parents=True)
                state = dict(segment="1", zone="calibrated", time_s="0.0", vehicle_id="3",
                             speed_kmh="41", x_m="5", y_m="8", filtered_x_m="", filtered_y_m="")
                if case.endswith("_kf"):
                    state.update(filtered_x_m="4.8", filtered_y_m="7.9")
                write_csv(dest/"states.csv", [state, dict(state, vehicle_id="1")])
                write_csv(dest/"forecasts.csv", [dict(state, horizon_s="1.0",
                                                       pred_x_m="3", pred_y_m="2")])
            data = read_states(grid, {0.: 0, 1.: 1}, {"1"})
            self.assertEqual(data[0][0]["3"]["p"], [5., 8.])
            self.assertEqual(data[1][0]["3"]["p"], [4.8, 7.9])
            for run in data:
                self.assertNotIn("1", run[0])
                self.assertEqual(run[0]["3"]["f"]["1"], [3., 2.])
                self.assertFalse(run[1])

    def test_local_origins_and_registration_are_independent(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pixels = np.array([[20, 30], [120, 30], [120, 230], [20, 230]], float)
            main = dict(image_size=(640, 360), image_points=pixels+100,
                        ground_m=pixels/10, reference_s=0)
            source = dict(resolution=(640, 360), pixels=pixels, metres=pixels/10,
                          reference=0, main=main)
            for name, dx in (("alignment", 0), ("alignment_main", 4)):
                m = np.eye(3)
                m[0, 2] = dx
                row = {f"s{i}{j}": m[i, j] for i in range(3) for j in range(3)}
                write_csv(folder/(name+".csv"), [dict(row, time_s=0, status="ok")])
            view, ticks, transforms = geometry(folder, source)
            self.assertEqual(ticks, [0.])
            a, b = transforms[0]
            np.testing.assert_allclose(project(a, [20, 30]), [2, 3])
            np.testing.assert_allclose(project(b, [116, 130]), [2, 3])
            self.assertLess(project(view.canvas, [2, 3])[0], view.panel/2)
            self.assertGreater(project(view.main_canvas, [2, 3])[0], view.panel/2)


if __name__ == "__main__":
    unittest.main()
