"""Exercise TAPNext preprocessing and state isolation without downloading checkpoints."""

import csv
import importlib.util
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.compare_trackers import paired_errors, summarize
from track_prediction.cli import parser
from track_prediction.trackers import load_tracker

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from track_prediction.association import Box
    from track_prediction.multi import _contacts
    from track_prediction.tapnext import TAPNext, original_xy, queries_yx
    from track_prediction.video import Frame


class ConfigurationTests(unittest.TestCase):
    def test_cli_and_mode_validation(self):
        for cmd, tail in [("track", []), ("multi", ["--scene", "s", "--tapnext-reseed"])]:
            args = parser().parse_args([cmd, "--video", "v", "--out", "o",
                                        "--tracker", "tapnext", *tail])
            self.assertEqual(args.tracker, "tapnext")
            self.assertIsNone(args.tracker_weights)
        with self.assertRaisesRegex(ValueError, "tapnext-reseed"):
            load_tracker("lk", None, "auto", reseed=True)

    def test_third_tracker_cannot_change_reference_or_fill_a_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp)/n for n in ("lk", "co", "tap", "reset")]
            for n, folder in enumerate(folders):
                folder.mkdir()
                with (folder/"states.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow("vehicle_id zone time_s segment".split())
                    for i in (1, 2, 3):
                        w.writerow([i, "main", 0, 1])
                        if not (i == 2 and n == 2):
                            w.writerow([i, "main", .5, 1])
                with (folder/"forecasts.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(("vehicle_id zone time_s segment target_s horizon_s "
                                "pred_x_m pred_y_m error_m").split())
                    for i in (1, 2, 3):
                        w.writerow([i, "main", 0, 1, .5, .5, n, 0, .12])
            ref = {(str(i), "main", .5): (1, 0) for i in (1, 2, 3)}
            data = paired_errors(*folders[:2], ref, {"1"}, tap=folders[2], reset=folders[3])
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]["vehicle_id"], "3")
            scores = summarize(data, ("lk", "co", "tap", "reset"))[0]
            self.assertEqual([scores[m+"_m"] for m in ("lk", "co", "tap", "reset")], [1, 0, 1, 2])
            self.assertEqual(scores["tap_self_m"], .12)


@unittest.skipUnless(VIDEO, "requires video extras")
class TAPNextTests(unittest.TestCase):
    def test_rectangular_frame_cell_centres(self):
        points = np.float32([[0, 0], [1003, 40], [1279, 719]])
        query = queries_yx(points, (1280, 720))
        self.assertEqual(query.shape, (1, 3, 3))
        np.testing.assert_allclose(query[0, 1], [0, 40.5*256/720, 1003.5*256/1280])
        np.testing.assert_allclose(original_xy(query[0, :, 1:], (1280, 720)), points, atol=.0001)
        with self.assertRaisesRegex(ValueError, "bootstapnext"):
            load_tracker("tapnext", "missing/bootstapnext_ckpt.npz", "cpu")

    def test_persistent_streams_do_not_reseed_every_frame(self):
        pts = np.float32([[30, 20], [34, 37], [33, 21], [37, 45], [40, 25], [41, 34]])
        boxes = {"v": Box(0, "car", .9, np.float32([12, 10, 60, 60]))}
        history = {"v": (boxes["v"], boxes["v"].foot)}

        class Persistent:
            persistent = True

            def previous_points(self, key):
                return pts[:, None]

            def advance(self, q, key):
                return q, np.ones(len(q), bool)

        with patch("track_prediction.multi._corners", side_effect=AssertionError):
            result = _contacts(None, None, history, boxes, Persistent())
        self.assertEqual(result["v"][1:], ("tracked", 6, 6))
        np.testing.assert_allclose(result["v"][0], boxes["v"].foot)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional PyTorch")
    def test_state_by_id_visibility_recovery_and_reseed(self):
        import torch
        backend = TAPNext.__new__(TAPNext)
        backend.torch, backend.device = torch, "cpu"
        backend.buffer, backend.streams = deque(maxlen=2), {}
        backend.calls = backend.starts = 0
        backend.persistent = True
        steps = []

        def predict(video, state=None, query_points=None):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(tuple(video.shape), (1, 1, 256, 256, 3))
            np.testing.assert_allclose(video[0, 0, 0, 0].numpy(), [1., 1/255, -1.], atol=1e-6)
            if state is None:
                self.assertIsNotNone(query_points)
                steps.append(0)
                return None, None, None, (query_points, 0)
            self.assertIsNone(query_points)
            q, step = state
            steps.append(step+1)
            logits = torch.ones((1, 1, 3, 1))
            if step == 0:
                logits[0, 0, 1] = -1
            pred = q[:, None, :, 1:].clone()
            pred[0, 0, 2] = float("nan")
            return pred, None, logits, (q, step+1)

        backend.model = predict
        points = np.float32([[[11, 7]], [[16, 3]], [[8, 6]]])
        image = np.full((10, 20, 3), [0, 128, 255], np.uint8)
        backend.push(Frame(0, image))
        backend.push(Frame(.1, image))
        xy, vis = backend.advance(points, key="a")
        np.testing.assert_allclose(xy[:2], points[:2], atol=1e-5)
        self.assertEqual(vis.tolist(), [True, False, False])
        backend.advance(points, key="b")
        backend.retain({"a"})
        self.assertIsNone(backend.previous_points("b"))
        for i in (2, 3):
            backend.push(Frame(i/10, image))
            _, mask = backend.advance(backend.previous_points("a"), key="a")
            self.assertEqual(mask.tolist(), [True, i == 3, False])
        self.assertEqual(steps, [0, 1, 0, 1, 2, 3])
        backend.retain(set())
        backend.persistent = False
        backend.advance(points)
        backend.advance(points)
        self.assertEqual(steps[-4:], [0, 1, 0, 1])
        self.assertFalse(backend.streams)
