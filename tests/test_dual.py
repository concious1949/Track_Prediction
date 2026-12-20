"""Dual-road projection and offline identity reconciliation tests."""

import importlib.util
import unittest

import numpy as np

from track_prediction.association import Box, reconnect
from track_prediction.geometry import Scene, project
from track_prediction.motion import Observation

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from examples.lane_calibration import calibrate
    from track_prediction.multi import MeasurementRoad, RoadMotions
    from track_prediction.traffic_view import _smooth_boxes


class ReconnectionTests(unittest.TestCase):
    def sample(self, ambiguous=False):
        tracks = {}
        for i in range(21):
            t, x = i/30, 100+4*i
            tracks[t] = {}
            if i <= 6 or i >= 14:
                k = "a" if i <= 6 else "b"
                tracks[t][k] = Box(t, "car", .8, np.array([x, 90, x+60, 130]))
                if ambiguous and k == "b":
                    tracks[t]["c"] = Box(t, "car", .7, np.array([x, 92, x+60, 132]))
        return tracks, {t: np.eye(3) for t in tracks}

    def test_no_invented_frames_or_altered_boxes(self):
        raw, matrices = self.sample()
        result = reconnect(raw, matrices)
        self.assertIs(result[20/30]["a"], raw[20/30]["b"])
        self.assertEqual(result[10/30], {})
        self.assertEqual(result.keys(), raw.keys())

    def test_ambiguous_or_unregistered_cars_stay_separate(self):
        raw, matrices = self.sample(ambiguous=True)
        self.assertEqual(set(reconnect(raw, matrices)[20/30]), {"b", "c"})
        raw, matrices = self.sample()
        result = reconnect(raw, dict.fromkeys(matrices))
        self.assertEqual(set(result[20/30]), {"b"})

    def test_confident_parked_car_survives(self):
        tracks = {i/30: {k: Box(i/30, "car", score, np.array([200, 70, 245, 100]))
                         for k, score in [("good", .86), ("weak", .22)]} for i in range(50)}
        result = reconnect(tracks, {t: np.eye(3) for t in tracks})
        self.assertTrue(all(set(row) == {"good"} for row in result.values()))


@unittest.skipUnless(VIDEO, "requires video extras")
class RoadTests(unittest.TestCase):
    def test_check_points_do_not_fit_the_mapping(self):
        camera = np.array([[40., 5., 150], [0, -4., 360], [0, .04, 1.]])
        controls = np.array([[0, 6], [0, 0], [3.75, 6], [3.75, 0]])
        config = dict(image_size=[720, 480], reference_s=1., dash_m=6., lane_m=3.75,
                      bounds_m=[-2, -2, 6, 20],
                      control_px=project(camera, controls),
                      check_px=project(camera, controls+[0, 12]),
                      edge_px=project(camera, [[[-2, 0], [-2, 16]], [[6, 0], [6, 16]]]))
        scene, check = calibrate(config)
        np.testing.assert_allclose(check["check_length_m"], 6., atol=1e-6)
        config["check_px"][0] += [12., 9.]
        again, changed = calibrate(config)
        np.testing.assert_allclose(scene.h, again.h)
        self.assertNotEqual(check["check_length_m"], changed["check_length_m"])

    def test_independent_alignment_and_segment_restart(self):
        p = np.array([[10., 10], [100, 10], [100, 110], [10, 110]])
        left = Scene((320, 200), p, p)
        right = Scene((320, 200), p+[160, 0], p/10)
        shift = np.array([[1., 0, 20], [0, 1, 0], [0, 0, 1]])
        road = MeasurementRoad(left, main=right, main_matrices={0: shift, 1: None})
        self.assertIsNone(road.locate(1, np.eye(3), (155, 40)))
        zone, area, uv = road.locate(0, None, (155, 40))
        self.assertEqual(zone, "main")
        np.testing.assert_allclose(project(area.h, uv), [1.5, 4.])
        engine = RoadMotions("cv", True)
        for i in range(5):
            s = engine.update("k", "calibrated", left, Observation(.1*i, "k", 30+i, 40))
        self.assertIsNotNone(s.speed_kmh)
        s = engine.update("k", zone, area, Observation(.5, "k", *uv))
        self.assertEqual(s.segment, 2)
        self.assertIsNone(s.speed_kmh)
        self.assertEqual(s.zone, "main")

    def test_smoothing_ignores_gaps_and_keeps_linear_motion(self):
        rows = [{"a": {"box": [i, 10, i+80, 70]}} for i in range(10)]
        rows[6] = {}
        rows[7]["a"]["box"][0] += 8
        _smooth_boxes(rows, np.arange(10)/30)
        self.assertEqual(rows[3]["a"]["box"], [3, 10, 83, 70])
        self.assertEqual(rows[6], {})
        self.assertEqual(rows[7]["a"]["box"][0], 15)
