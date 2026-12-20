"""Checks for pairing, timing and weighting in the saved-track motion comparison."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.compare_trackers import common_errors, write_csv

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from examples.motion_grid import (
        MODELS, TRACKERS, factor_ranges, load_points, speed_table, summarize_grid,
    )


class PairingTests(unittest.TestCase):
    def test_arbitrary_names_require_the_same_actual_target(self):
        with TemporaryDirectory() as tmp:
            paths = {name: Path(tmp)/name for name in ("lk_cv", "tap_ca_kf")}
            ref = {}
            for name, path in paths.items():
                path.mkdir()
                forecasts, states = [], []
                for k in ("1", "2", "3", "4", "5"):
                    base = dict(vehicle_id=k, segment="1", zone="main")
                    t = .6 if k == "4" and name == "lk_cv" else .5
                    forecasts.append(dict(**base, time_s=0, horizon_s=.5, target_s=t,
                                          pred_x_m=3, pred_y_m=4, error_m=2))
                    states.append(dict(**base, time_s=0))
                    if name == "tap_ca_kf" and k == "3":
                        base["segment"] = "2"
                    if not (name == "lk_cv" and k == "5"):
                        states.append(dict(**base, time_s=t))
                    ref[k, "main", t] = (0, 0)
                write_csv(path/"states.csv", states)
                write_csv(path/"forecasts.csv", forecasts)
            paired = common_errors(paths, ref, {"1"})
            self.assertEqual([e["vehicle_id"] for e in paired], ["2"])
            self.assertEqual(paired[0]["tap_ca_kf_m"], 5)
            self.assertEqual(paired[0]["lk_cv_self_m"], 2)


@unittest.skipUnless(VIDEO, "requires video extras")
class MotionGridTests(unittest.TestCase):
    def test_speed_differences_require_adjacency_and_all_segments(self):
        data = {("4", "main"): [
            (0, {"a": (1, 0), "b": (1, 0)}),
            (.1, {"a": (1, 2), "b": (1, 1)}),
            (.3, {"a": (1, 20), "b": (1, 35)}),
            (.4, {"a": (2, 40), "b": (1, 45)}),
        ]}
        table, stats = speed_table(data, [0, .1, .2, .3, .4], ["a", "b"])
        self.assertEqual([r["continuous"] for r in table], [0, 1, 0, 0])
        self.assertEqual([s["mean_step_kmh"] for s in stats], [2, 1])

    def test_weighting_and_road_strata(self):
        errors = [dict(horizon_s=.5, vehicle_id=k, zone=z, lk_cv_m=v, lk_cv_self_m=1)
                  for k, z, v in [("2", "main", 2), ("2", "main", 4), ("5", "calibrated", 9)]]
        summary, by_car = summarize_grid(errors, ["lk_cv"])
        self.assertEqual(len(by_car), 2)
        overall = next(r for r in summary if r["zone"] == "all")
        self.assertEqual((overall["n"], overall["ids"]), (3, 2))
        self.assertEqual(overall["mean_m"], 5)
        self.assertEqual(overall["per_id_m"], 6)
        self.assertEqual(overall["median_m"], 4)

    def test_factor_ranges_by_row_and_column(self):
        data = [dict(horizon_s=.5, zone="all", tracker=t, model=m, mean_m=i + j*2)
                for i, t in enumerate(TRACKERS) for j, m in enumerate(MODELS)]
        full, cv = factor_ranges(data)
        self.assertEqual((full["motion_range_m"], full["tracker_range_m"]), (6, 3))
        self.assertEqual((cv["motion_range_m"], cv["tracker_range_m"]), (2, 3))

    def test_merge_uses_box_order_and_rejects_mismatched_times(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_csv(folder/"boxes.csv", [
                dict(vehicle_id="4", zone="main", time_s=.1),
                dict(vehicle_id="4", zone="calibrated", time_s=.2)])
            for name, t in [("tracks_aligned", .2), ("tracks_main_aligned", .1)]:
                write_csv(folder/(name+".csv"), [dict(time_s=t, vehicle_id="4", u_px=8, v_px=4)])
            points = load_points(folder, {.1, .2})
            self.assertEqual([(z, p.time_s) for z, p in points], [("main", .1), ("calibrated", .2)])
            with self.assertRaises(ValueError):
                load_points(folder, {.1})
            write_csv(folder/"tracks_aligned.csv", [dict(time_s=.3, vehicle_id="4", u_px=8, v_px=4)])
            with self.assertRaises(ValueError):
                load_points(folder, {.1, .2, .3})


if __name__ == "__main__":
    unittest.main()
