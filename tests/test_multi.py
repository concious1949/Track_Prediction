"""Regression tests for camera motion, vehicle association and multi-car playback."""

import csv
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from track_prediction.association import Associator, Box, associate
from track_prediction.cli import parser, run
from track_prediction.geometry import Scene, project


VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    import av
    import cv2

    from track_prediction.multi import ContactGate, MeasurementRoad
    from track_prediction.preview import PreviewWriter
    from track_prediction.stabilization import PanStabilizer, Stabilizer
    from track_prediction.video import Frame


def box(t, x, score=.8):
    return Box(t, "car", score, np.array([x, 100, x+60, 150], float))


class AssociationTests(unittest.TestCase):
    def test_ids_survive_reordering_weak_detections_and_short_gaps(self):
        a = Associator()
        a.update(0, [box(0, 30), box(0, 200)])
        match = a.update(.03, [box(.03, 203), box(.03, 33, .2), box(.03, 310, .2)])
        self.assertEqual(set(match), {1, 2})
        self.assertEqual(match[1].rect[0], 33)
        self.assertFalse(a.update(.06, []))
        self.assertEqual(set(a.update(.12, [box(.12, 40)])), {1})
        self.assertEqual(set(a.update(1., [box(1., 42)])), {3})

    def test_empty_frames_and_short_false_detections(self):
        detections = {i: [box(i, 90)] for i in [0., .1, .2, .3]}
        detections[.1].append(box(.1, 210))
        result = associate([0., .1, .2, .3, .4], detections)
        self.assertEqual(list(result[.1]), ["1"])
        self.assertEqual(result[.4], {})


@unittest.skipUnless(VIDEO, "requires video extras")
class TrafficTests(unittest.TestCase):
    def test_extrapolation_must_be_explicit(self):
        pts = [[10, 10], [210, 10], [210, 180], [10, 180]]
        scene = Scene((400, 200), pts, pts)
        self.assertFalse(MeasurementRoad(scene).contains([270, 100]))
        road = MeasurementRoad(scene, [250, 10, 340, 180])
        self.assertEqual(road.zone([270, 100]), "extended")
        self.assertEqual(road.zone([90, 100]), "calibrated")
        self.assertFalse(road.contains([235, 100]))

    def test_outlier_does_not_replace_last_good_point(self):
        gate = ContactGate()
        for i in range(6):
            self.assertTrue(gate.accept("a", i/30, np.array([0., i*.4])))
        self.assertFalse(gate.accept("a", .2, np.array([0., -1.5])))
        self.assertTrue(gate.accept("b", .2, np.array([0., -1.5])))
        self.assertTrue(gate.accept("a", 7/30, np.array([0., 2.8])))

    def test_large_pan(self):
        img = np.random.default_rng(19).integers(0, 256, (480, 640, 3), np.uint8)
        shifted = cv2.warpAffine(img, np.float32([[1, 0, 150], [0, 1, 83]]), (640, 480))
        reg = PanStabilizer(Stabilizer(Frame(0, img)))
        result = reg.register(Frame(1, shifted))
        self.assertEqual(result.status, "ok")
        np.testing.assert_allclose(project(result.matrix, [350, 283]), [200, 200], atol=1)

    def test_full_command_keeps_empty_frame_and_independent_ids(self):
        with tempfile.TemporaryDirectory() as base:
            path = Path(base)
            image = np.random.default_rng(12).integers(0, 256, (360, 640, 3), np.uint8)
            points = [[10, 10], [630, 10], [630, 350], [10, 350]]
            Scene((640, 360), points, np.array(points)/20, 0).save(path/"s.json")
            writer = PreviewWriter(path/"in.mp4")
            for i in range(26):
                writer.write(i/30, image)
            writer.close()
            fake = [("car", .84, 40, 120, 100, 180), ("car", .8, 220, 80, 330, 180)]
            args = parser().parse_args(["multi", "--scene", str(path/"s.json"),
                                        "--video", str(path/"in.mp4"), "--out", str(path)])
            with patch("track_prediction.multi.YoloX") as detector, redirect_stdout(io.StringIO()):
                detector.return_value.side_effect = [fake]*12 + [[]] + [fake]*13
                run(args)
                self.assertEqual(detector.return_value.call_count, 26)
            with av.open(str(path/"traffic.mp4")) as movie:
                self.assertEqual(len(list(movie.decode(video=0))), 26)
            with (path/"states.csv").open() as fp:
                self.assertEqual(len(list(csv.DictReader(fp))), 50)
            html = (path/"index.html").read_text(encoding="utf-8")
            data = json.loads(html.split('id="payload">')[1].split("</script>")[0])
            self.assertFalse(data["rows"][12])
            self.assertEqual(set(data["rows"][13]), {"1", "2"})
            self.assertEqual(len(data["ticks"]), 26)
            self.assertIn("0.5", data["rows"][-1]["1"]["errors"])
            self.assertNotIn("{{player.", html)
