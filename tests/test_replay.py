"""Regression tests for the offline player. No browser or network required."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from track_prediction.geometry import Scene
from track_prediction.motion import Observation, State
from track_prediction.reports import save_tracks, write_reports


VIDEO = importlib.util.find_spec("av") and importlib.util.find_spec("cv2")
if VIDEO:
    from track_prediction.replay import _attach_errors, export_replay
    from track_prediction.video import Frame


def record(t, segment=1):
    return dict(t=t, xy=[t, 1.], errors={}, segment=segment)


def prediction(t, h, segment=1):
    return dict(vehicle_id="A", time_s=t, target_s=t+h, horizon_s=h, segment=segment,
                pred_x_m=t+h+.25, pred_y_m=1, observed_x_m=t+h, observed_y_m=1,
                error_m=.25)


@unittest.skipUnless(VIDEO, "requires video extras")
class ReplayTests(unittest.TestCase):
    def test_compare_on_arrival_and_keep_multiple_horizons(self):
        frames = [record(t) for t in [0., .5, 1., 2.]]
        other = dict(prediction(0, 1), vehicle_id="B")
        pending = dict(prediction(0, 3), error_m="")
        rows = [prediction(0, 1), prediction(.5, .5), other, pending]
        self.assertEqual(_attach_errors(frames, rows, "A"), [.5, 1, 3])
        self.assertFalse(frames[0]["errors"] or frames[1]["errors"] or frames[3]["errors"])
        self.assertEqual(frames[2]["errors"][.5]["start"], 1)
        self.assertEqual(frames[2]["errors"][1]["predicted"], [1.25, 1.])
        self.assertEqual(frames[2]["errors"][1]["observed"], [1., 1.])

    def test_interpolated_label_and_segment_boundary(self):
        items = [record(0), record(.44), record(.5, None), record(.56), record(.7, 2)]
        _attach_errors(items, [prediction(0, .5), prediction(0, .7)], "A")
        self.assertFalse(items[2]["errors"])
        self.assertEqual(items[3]["errors"][.5]["observed"], [.5, 1.])
        self.assertFalse(items[4]["errors"])

    def test_corrupt_forecast_cannot_be_displayed(self):
        with self.assertRaises(ValueError):
            _attach_errors([record(0), record(1)], [dict(prediction(0, 1), error_m=7.)], "A")

    def test_portable_export_preserves_times_and_escapes_labels(self):
        scene = Scene((320, 200), [[0, 0], [319, 0], [319, 199], [0, 199]],
                      [[0, 0], [319, 0], [319, 199], [0, 199]])
        times = [0., .12, .31, .5, .84]
        observations = [Observation(t, "A", 30+t, 60) for t in times]
        states = [State(o, 1, np.array([o.u_px, o.v_px]), np.array([1., 0.]))
                  for o in observations]

        def video(*args):
            for i, t in enumerate(times):
                yield Frame(t, np.full((200, 320, 3), i*25, np.uint8))

        with tempfile.TemporaryDirectory() as d, patch("track_prediction.replay.frames", video):
            path = Path(d)
            save_tracks(path/"tracks.csv", observations)
            write_reports(path, states, [.5, 1], None)
            out = path/"view.html"
            export_replay(None, scene, [path], out, ["</script>"])
            html = out.read_text(encoding="utf-8")
            data = json.loads(html.split('id="payload">')[1].split('</script>')[0])
            self.assertNotIn("{{player.", html)
            self.assertEqual(data["clips"][0]["label"], "</script>")
            captured = data["clips"][0]["frames"]
            self.assertEqual([f["t"] for f in captured], times)
            self.assertEqual(len(set(f["jpg"] for f in captured)), len(times))
            self.assertEqual(captured[3]["errors"]["0.5"]["start"], 0)
            self.assertFalse(captured[2]["errors"])
            save_tracks(path/"tracks.csv", [Observation(0, "A", 0., 0.)])
            with self.assertRaises(ValueError):
                export_replay(None, scene, [path], out)
