"""Fast checks for the shared tracker interface; model tests are opt-in."""

import os
import unittest
from pathlib import Path

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

if cv2 is not None:
    import numpy as np

    from track_prediction.trackers.base import LostTrack, advance_anchor
    from track_prediction.trackers.factory import TRACKERS, create_tracker
    from track_prediction.trackers.optical_flow import OpticalFlowTracker


class FakeFrame:
    def __init__(self, time_s, bgr):
        self.time_s = time_s
        self.bgr = bgr

    @property
    def size(self):
        return self.bgr.shape[1], self.bgr.shape[0]


def synthetic_frames(count=40):
    width, height = 320, 240
    rng = np.random.default_rng(7)
    background = np.full((height, width, 3), 90, np.uint8)
    background[60:130, 10:300] = np.clip(
        90 + rng.integers(-20, 21, size=(70, 290, 3)), 0, 255
    )
    patch = np.clip(
        150 + rng.integers(-40, 41, size=(34, 46, 3)), 0, 255
    ).astype(np.uint8)
    frames = []
    for t in range(count):
        image = background.copy()
        x, y = 20 + 4 * t, 100 + t
        image[y:y + 34, x:x + 46] = patch
        frames.append(FakeFrame(t / 30.0, image))
    return frames


@unittest.skipIf(cv2 is None, "需要安装视频依赖 opencv-python")
class TrackerInterfaceTests(unittest.TestCase):
    def test_advance_anchor_translation(self):
        reference = np.array([[10., 10.], [20., 10.], [20., 20.], [10., 20.],
                              [15., 15.]], dtype=np.float32)
        current = reference + np.array([8., -3.], dtype=np.float32)
        anchor, inliers = advance_anchor(
            np.array([15., 20.]), reference, current, np.ones(5, dtype=bool)
        )
        self.assertEqual(int(inliers.sum()), 5)
        np.testing.assert_allclose(anchor, [23., 17.], atol=1e-3)

    def test_advance_anchor_rejects_too_few_visible_points(self):
        reference = np.arange(10, dtype=np.float32).reshape(5, 2)
        visible = np.array([True, True, False, False, False])
        anchor, inliers = advance_anchor(
            np.array([0., 0.]), reference, reference, visible, min_points=3
        )
        self.assertIsNone(anchor)
        self.assertFalse(inliers.any())

    def test_factory_choices(self):
        self.assertIn("cotracker_online", TRACKERS)
        self.assertIn("yolo", TRACKERS)
        with self.assertRaises(ValueError):
            create_tracker("missing", None)

    def test_optical_flow_matches_rigid_motion(self):
        frames = synthetic_frames()
        box = (20, 100, 46, 34)
        tracker = create_tracker("optical_flow", frames[0], box=box)
        updates = []
        for frame in frames:
            updates.extend(tracker.push(frame))
        updates.extend(tracker.flush())
        self.assertEqual(len(updates), len(frames))
        last = updates[-1].anchor
        expected = (20 + 46 / 2 + 4 * (len(frames) - 1),
                    100 + 34 - 1 + (len(frames) - 1))
        self.assertAlmostEqual(last[0], expected[0], delta=1.0)
        self.assertAlmostEqual(last[1], expected[1], delta=1.0)

    def test_lost_track_is_exported(self):
        self.assertTrue(issubclass(LostTrack, Exception))
        with self.assertRaises(LostTrack):
            OpticalFlowTracker((0, 0, 8, 8)).push(
                FakeFrame(0.0, np.zeros((40, 40, 3), np.uint8))
            )


def _model_weights_available():
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "weights/cotracker/scaled_online.pth",
        root / "weights/cotracker/scaled_offline.pth",
        root / "weights/tapnext/bootstapnext_ckpt.npz",
    ]
    return all(path.is_file() for path in paths)


@unittest.skipIf(cv2 is None, "需要安装视频依赖 opencv-python")
@unittest.skipUnless(os.environ.get("RUN_MODEL_TESTS") == "1",
                     "设置 RUN_MODEL_TESTS=1 后运行模型冒烟测试")
@unittest.skipUnless(_model_weights_available(), "模型权重尚未下载")
class ModelTrackerSmokeTests(unittest.TestCase):
    def _check(self, name, last_time):
        frames = synthetic_frames(12)
        box = (20, 100, 46, 34)
        tracker = create_tracker(name, frames[0], box=box, device="auto")
        updates = []
        for frame in frames:
            updates.extend(tracker.push(frame))
        updates.extend(tracker.flush())
        self.assertEqual(len(updates), len(frames))
        expected = (20 + 46 / 2 + 4 * (len(frames) - 1),
                    100 + 34 - 1 + (len(frames) - 1))
        anchor = updates[-1].anchor
        self.assertIsNotNone(anchor)
        self.assertAlmostEqual(anchor[0], expected[0], delta=2.0)
        self.assertAlmostEqual(anchor[1], expected[1], delta=2.0)
        self.assertLessEqual(updates[-1].available_s, last_time + 1e-6)

    def test_cotracker_online(self):
        self._check("cotracker_online", 11 / 30.0)

    def test_cotracker_offline(self):
        self._check("cotracker_offline", 11 / 30.0)

    def test_tapnext(self):
        self._check("tapnext", 11 / 30.0)


if __name__ == "__main__":
    unittest.main()
