"""Check model conventions, shared contact logic and paired scoring without weights."""

import csv
import importlib.util
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.compare_trackers import paired_errors, summarize
from track_prediction.association import Box
from track_prediction.cli import parser

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from track_prediction.cotracker3 import CoTracker3, load_tracker
    from track_prediction.multi import _contacts
    from track_prediction.video import Frame


@unittest.skipUnless(VIDEO, "requires video extras")
class TrackerTests(unittest.TestCase):
    def test_default_cli_and_explicit_model(self):
        for command in ("multi", "track"):
            argv = [command, "--video", "test.mp4", "--out", "result"]
            if command == "multi":
                argv += ["--scene", "scene.json"]
            self.assertEqual(parser().parse_args(argv).tracker, "lk")
            args = parser().parse_args(argv + ["--tracker", "cotracker3", "--device", "cpu"])
            self.assertEqual(args.device, "cpu")
            self.assertEqual(args.tracker, "cotracker3")
        self.assertIsNone(load_tracker("lk", None, "auto"))
        with self.assertRaisesRegex(ValueError, "scaled_offline"):
            load_tracker("cotracker3", Path("missing/scaled_offline.pth"), "auto")

    def test_batch_does_not_mix_cars_or_hide_fallback(self):
        def box(x):
            return Box(0, "car", .9, np.array([x, 10, x+50, 60], float))
        old = {"a": box(20), "b": box(100)}
        history = {k: (b, b.foot) for k, b in old.items()}
        boxes = {"a": box(23), "b": box(98), "c": box(200)}
        pts = np.float32([[30, 20], [34, 37], [33, 21], [37, 45], [40, 25], [41, 34]])
        pts = pts.reshape(-1, 1, 2)

        class Batch:
            def advance(self, queries):
                valid = np.arange(len(queries)) < 9
                return queries + np.float32([2, 0]), valid

        with patch("track_prediction.multi._corners", side_effect=[pts, pts[:5]+80]):
            result = _contacts(None, None, history, boxes, Batch())
        self.assertEqual(result["a"][1:], ("tracked", 6, 6))
        np.testing.assert_allclose(result["a"][0], [47.12, 59])
        self.assertEqual(result["b"][1:], ("few_visible", 5, 3))
        np.testing.assert_array_equal(result["b"][0], boxes["b"].foot)
        self.assertEqual(result["c"][1:], ("start", 0, 0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires optional PyTorch")
    def test_queries_use_penultimate_frame_and_no_future_pixels(self):
        import torch
        tracker = CoTracker3.__new__(CoTracker3)
        tracker.torch, tracker.device, tracker.calls = torch, "cpu", 0
        tracker.buffer = deque(maxlen=3)

        def check(video, queries):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(tuple(video.shape), (1, 3, 3, 8, 12))
            self.assertEqual(video[0, :, :, 0, 0].tolist(), [[200, 2, i] for i in (1, 2, 3)])
            self.assertEqual(queries[0, 0].tolist(), [1, 3, 4])
            tracks = queries[..., 1:].unsqueeze(1).repeat(1, 3, 1, 1)
            tracks[0, -1, 0, 0] += 2
            tracks[0, -1, 1, 0] = float("nan")
            tracks[0, -1, 2, 1] = 8
            vis = torch.ones((1, 3, 4), dtype=torch.bool)
            vis[0, -1, 3] = False
            return tracks, vis

        tracker.model = check
        for i in range(4):
            tracker.push(Frame(i/30, np.full((8, 12, 3), [i, 2, 200], np.uint8)))
        xy, mask = tracker.advance(np.float32([[[3, 4]]]*4))
        self.assertEqual(xy.shape, (4, 1, 2))
        np.testing.assert_array_equal(xy[0, 0], [5, 4])
        self.assertEqual(mask.tolist(), [True, False, False, False])


class ScoringTests(unittest.TestCase):
    def test_use_common_box_excluding_parked_and_interpolated_targets(self):
        with tempfile.TemporaryDirectory() as base:
            lk, co = Path(base)/"lk", Path(base)/"co"
            ref = {}
            for d, x in ((lk, 2), (co, 5)):
                d.mkdir()
                with (d/"states.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow("vehicle_id zone time_s segment".split())
                    for i in range(1, 5):
                        w.writerow([i, "main", 0, 1])
                        if not (i == 3 and d == co):
                            w.writerow([i, "main", .5, 2 if i == 4 else 1])
                with (d/"forecasts.csv").open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(("vehicle_id zone time_s segment target_s horizon_s "
                                "pred_x_m pred_y_m error_m").split())
                    for i in range(1, 5):
                        w.writerow([i, "main", 0, 1, .5, .5, x, 0, .1])
                        ref[str(i), "main", .5] = (3, 0)
            errors = paired_errors(lk, co, ref, {"1"})
            self.assertEqual([r["vehicle_id"] for r in errors], ["2"])
            stats = summarize(errors)[0]
            self.assertEqual((stats["lk_m"], stats["co_m"], stats["co_self_m"]), (1, 2, .1))
