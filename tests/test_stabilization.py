"""Registration, CSV replay, missing frames and video preview regression tests."""

import csv
import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from track_prediction.cli import parser, run
from track_prediction.geometry import Scene, project
from track_prediction.motion import Observation
from track_prediction.reports import read_tracks


VIDEO = importlib.util.find_spec("cv2") and importlib.util.find_spec("av")
if VIDEO:
    import av
    import cv2

    from track_prediction.preview import Preview
    from track_prediction.stabilization import Stabilizer, align_tracks, make_stabilizer
    from track_prediction.video import Frame


@unittest.skipUnless(VIDEO, "requires the video extra")
class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.size = (480, 320)
        self.image = np.random.default_rng(2026).integers(30, 220, (320, 480, 3), np.uint8)
        self.reference = Frame(0, self.image)
        self.scene = Scene(self.size, [[10, 10], [470, 10], [470, 310], [10, 310]],
                           [[0, 30], [46, 30], [46, 0], [0, 0]], 0, "test")
        self.reg = Stabilizer(self.reference, {"check": [[120, 120, 280, 230]]})

    def test_inverse_motion_with_independent_controls(self):
        transform = np.array([[1, .003, 6], [-.002, 1, -4], [1.e-5, -1.e-5, 1.]])
        shifted = cv2.warpPerspective(self.image, transform, self.size)
        result = self.reg.register(Frame(.2, shifted))
        self.assertEqual(result.status, "ok")
        self.assertGreater(result.check_count, 8)
        self.assertGreater(result.check_before_px, 5)
        self.assertLess(result.check_after_px, .5)
        raw = Observation(.2, "test", *project(transform, [150, 200]))
        aligned = result.transform(raw)
        np.testing.assert_allclose([aligned.u_px, aligned.v_px], [150, 200], atol=.3)
        np.testing.assert_allclose(project(self.scene.h @ result.matrix, [raw.u_px, raw.v_px]),
                                   [14, 11], atol=.03)

    def test_rejects_bad_alignment_and_recovers(self):
        empty = Frame(.1, np.zeros_like(self.image))
        result = self.reg.register(empty)
        self.assertIsNone(result.transform(Observation(.1, "car", 100, 100)))
        self.assertNotEqual(result.status, "ok")
        self.assertEqual(self.reg.register(Frame(.2, self.image)).status, "ok")
        with self.assertRaises(ValueError):
            Stabilizer(empty)
        with self.assertRaises(ValueError):
            Stabilizer(self.reference, {"check": [[10, 20, 500, 200]]})
        with self.assertRaises(ValueError):
            self.reg.register(Frame(.2, self.image[:100]))

    def test_matching_csv_once_per_pts_and_skipping_failed_frames(self):
        def stream(*args):
            yield self.reference
            yield Frame(.0333, np.zeros_like(self.image))
            yield Frame(.07, self.image)
        obs = [Observation(t, k, 200, 200) for k in ("A", "B") for t in (0, .033, .07)]
        with patch("track_prediction.stabilization.frames", stream):
            aligned, checks = align_tracks(None, obs, self.reg)
            self.assertEqual(len(checks), 3)
            self.assertEqual([o.time_s for o in aligned], [0, 0, .07, .07])
            self.assertEqual([o.vehicle_id for o in aligned], ["A", "B", "A", "B"])
            with self.assertRaises(ValueError):
                align_tracks(None, [Observation(.02, "A", 200, 200)], self.reg)
            with self.assertRaises(ValueError):
                align_tracks(None, obs[::-1], self.reg)

    def test_scene_metadata_and_old_calibrations(self):
        file = self.base / "scene.json"
        self.scene.save(file)
        copy = Scene.load(file)
        self.assertEqual(copy.reference_s, 0)
        self.assertEqual(copy.scale_note, "test")
        with self.assertRaises(ValueError):
            make_stabilizer(None, copy, 2., None)
        copy.reference_s = None
        copy.save(file)
        with self.assertRaises(ValueError):
            make_stabilizer(None, Scene.load(file), None, None)

    def test_preview_uses_same_transform_as_trajectory(self):
        translated = cv2.warpAffine(self.image, np.float32([[1, 0, 6], [0, 1, 4]]), self.size)
        frame = Frame(.1, translated)
        preview = Preview(self.scene, 320, .5, None)
        result = self.reg.register(frame)
        ref = preview._road_view(self.reference, None, None)
        stabilized = preview._road_view(frame, None, None, result)
        uncorrected = preview._road_view(frame, None, None)
        def err(img):
            return cv2.absdiff(img, ref)[70:250, 80:280].mean()

        self.assertLess(err(stabilized), err(uncorrected) * .1)

    def test_headless_pipeline_and_offline_agree(self):
        video = self.base / "input.mkv"
        scene = self.base / "scene.json"
        self.scene.save(scene)
        with av.open(str(video), "w") as container:
            stream = container.add_stream("ffv1", rate=25)
            stream.codec_context.width, stream.codec_context.height = self.size
            stream.codec_context.pix_fmt = "bgr0"
            for i in range(16):
                motion = np.float32([[1, 0, i % 4], [0, 1, i % 3]])
                frame = cv2.warpAffine(self.image, motion, self.size)
                container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
            container.mux(stream.encode())
        args = ["--scene", str(scene), "--video", str(video), "--stabilize"]
        out = self.base / "online"
        offline = self.base / "offline"
        with redirect_stdout(io.StringIO()):
            run(parser().parse_args(["track", *args, "--no-preview", "--box", "60", "75",
                                     "100", "90", "--save-preview", "--save-replay",
                                     "--out", str(out)]))
            run(parser().parse_args(["analyze", *args, "--tracks", str(out / "tracks.csv"),
                                     "--out", str(offline)]))
        self.assertEqual(len(list(read_tracks(out / "tracks.csv"))), 16)
        self.assertNotEqual((out / "tracks.csv").read_bytes(),
                            (out / "tracks_aligned.csv").read_bytes())
        for name in ("states.csv", "forecasts.csv", "tracks_aligned.csv", "alignment.csv"):
            self.assertEqual((out / name).read_bytes(), (offline / name).read_bytes())
        with (out / "states.csv").open() as fp:
            speeds = [float(r["speed_kmh"]) for r in csv.DictReader(fp) if r["speed_kmh"]]
            self.assertLess(max(speeds), .3)
        self.assertTrue((out / "replay.html").is_file())
        with av.open(str(out / "preview.mp4")) as container:
            times = [f.time for f in container.decode(video=0)]
        np.testing.assert_allclose(times, np.arange(16)/25, atol=.0001)
