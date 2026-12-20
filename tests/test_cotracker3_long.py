"""Model-free regression tests for causal query transfer and paired comparisons."""

import importlib.util
import unittest
from collections import deque
from unittest.mock import patch

import numpy as np

from examples.compare_trackers import co_deltas, summarize
from track_prediction.cli import parser

VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    from track_prediction.cotracker3 import CoTracker3, LongCoTracker3
    from track_prediction.trackers import load_tracker
    from track_prediction.multi import _contacts
    from track_prediction.association import Box


@unittest.skipUnless(VIDEO, "requires video extras")
class LongTrackTests(unittest.TestCase):
    def setUp(self):
        # Deterministic simulated motion of one pixel/frame. Only the past
        # time and location of a query are needed to compute the result.
        with patch.object(CoTracker3, "__init__", return_value=None):
            self.tracker = load_tracker("cotracker3-long", None, "cpu")
        self.tracker.buffer = deque([0], maxlen=8)
        self.tracker._predict = self.predict
        self.queries = []
        self.pts = np.float32([[10, 10], [17, 13], [34, 17], [23, 20], [30, 11], [25, 33]])

    def predict(self, queries):
        query = queries[0]
        self.queries.append(query.copy())
        frames = list(self.tracker.buffer)
        self.assertTrue(np.isfinite(query).all())
        self.assertTrue(((query[:, 0] >= 0) & (query[:, 0] < len(frames)-1)).all())
        result = query[:, 1:].copy()
        result[:, 0] += len(frames)-1-query[:, 0]
        return result, np.ones(len(query), bool)

    def test_cli_selects_distinct_mode(self):
        for name in ("track", "multi"):
            args = [name, "--tracker", "cotracker3-long", "--video", "v", "--out", "o"]
            cfg = parser().parse_args(args + (["--scene", "s"] if name == "multi" else []))
            self.assertEqual(cfg.tracker, self.tracker.name)
        self.assertTrue(isinstance(self.tracker, LongCoTracker3))

    def test_rolling_anchor_uses_committed_coordinates_and_bounded_memory(self):
        pts = self.pts
        for i in range(1, 36):
            self.tracker.buffer.append(i)
            pts, ok = self.tracker.advance(pts)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(pts, self.pts+[i, 0])
            q = self.queries[-1]
            origin = self.tracker.buffer[0] + q[0, 0]
            self.assertEqual(origin, 4*max(0, (i-4)//4))
            np.testing.assert_allclose(q[:, 1:], self.pts+[origin, 0])
            self.assertLessEqual(len(self.tracker.streams[None].samples), 7)
        self.assertEqual(self.tracker.starts, 1)
        self.assertEqual(self.tracker.longest, 35)
        self.assertEqual(self.tracker.multi_frame, 34)

    def test_interleaved_queries_reset_only_one_car(self):
        a, b = self.pts[:, None], self.pts[:5, None]+50
        self.tracker.buffer.append(1)
        self.tracker.advance_many({"a": a})
        self.tracker.buffer.append(2)
        batch = self.tracker.advance_many({"b": b, "a": self.tracker.previous_points("a")})
        self.assertEqual(len(self.queries), 2)
        self.assertEqual(self.queries[-1][:, 0].tolist(), [1]*5+[0]*6)
        np.testing.assert_allclose(batch["a"][0], a+[2, 0])
        np.testing.assert_allclose(batch["b"][0], b+[1, 0])
        self.tracker.retain({"b"})
        self.assertIsNone(self.tracker.previous_points("a"))
        self.tracker.buffer.append(3)
        batch = self.tracker.advance_many({"a": a+20, "b": self.tracker.previous_points("b")})
        np.testing.assert_allclose(batch["a"][0], a+[21, 20])
        np.testing.assert_allclose(batch["b"][0], b+[2, 0])
        self.assertEqual(self.tracker.starts, 3)

    def test_invisible_anchor_is_never_reused_or_spliced(self):
        def hide(q):
            xy, visible = self.predict(q)
            t = self.tracker.buffer[-1]
            if t == 4:
                visible[0] = False
                xy[0] = np.nan
            if t <= 7:
                visible[1] = False
            return xy, visible

        self.tracker._predict = hide
        pts = self.pts
        for i in range(1, 10):
            self.tracker.buffer.append(i)
            pts, ok = self.tracker.advance(pts)
            self.assertEqual(ok[0], i not in (4, 5))
            self.assertFalse(ok[1])
            self.assertTrue(ok[2:].all())
        self.assertEqual(len(self.queries[7]), 5)
        # Frame 4 was invisible. The closest earlier visible frame is 3.
        self.assertEqual(self.queries[7][0, 0], 2)
        np.testing.assert_allclose(pts[2:], self.pts[2:]+[9, 0])

    def test_contact_uses_one_batch_and_reuses_old_points(self):
        boxes = {k: Box(0, "car", .9, np.float32([x, 0, x+45, 50]))
                 for k, x in (("a", 5), ("b", 55))}
        history = {k: (v, v.foot) for k, v in boxes.items()}
        pts = self.pts[:, None]
        with patch("track_prediction.multi._corners", side_effect=[pts, pts+50]) as corners:
            for step in (1, 2):
                self.tracker.buffer.append(step)
                result = _contacts(None, None, history, boxes, self.tracker)
                self.assertEqual(result["a"][1:], ("tracked", 6, 6))
                self.assertEqual(result["b"][1:], ("tracked", 6, 6))
            self.assertEqual(corners.call_count, 2)
            self.assertEqual(len(self.queries), 2)


class ComparisonTests(unittest.TestCase):
    def test_change_sign_and_four_way_wins(self):
        results = []
        for k, old, new, t in (("a", .6, .2, 5), ("a", .3, .3, 6), ("b", .1, .4, 7)):
            r = dict(vehicle_id=k, time_s=t, zone="main", horizon_s=.5)
            for m, value in (("lk", .3), ("co", old), ("long", new), ("tap", .5)):
                r[m+"_m"] = r[m+"_self_m"] = value
            results.append(r)
        changes = co_deltas(results)
        self.assertEqual(changes[0]["samples"], 2)
        self.assertAlmostEqual(changes[0]["change_m"], -.2)
        self.assertAlmostEqual(changes[1]["change_m"], .3)
        totals = summarize(results, ("lk", "co", "long", "tap"))[0]
        self.assertEqual((totals["long_wins"], totals["co_wins"]), (1, 1))
