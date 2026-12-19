"""BootsTAPNext online point adapter."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ._torch import resolve_device
from .base import PointTracker


class TapNextTracker(PointTracker):
    """Feed one frame at a time and keep TAPNext's recurrent state."""

    IMAGE_SIZE = (256, 256)

    def __init__(self, box, weights, *, device="auto", vehicle_id="1"):
        super().__init__(box, vehicle_id)
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(f"找不到 TAPNext 权重文件 {self.weights}。")
        try:
            import torch
            from tapnet.tapnext.tapnext_torch import TAPNext
            from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
        except ModuleNotFoundError:
            raise
        self.torch = torch
        self.device = resolve_device(torch, device)
        model = TAPNext(image_size=self.IMAGE_SIZE)
        model = restore_model_from_jax_checkpoint(model, str(self.weights))
        self.model = model.to(self.device).eval()
        self.state = None
        self._queries = None
        self._scale = None
        self._prepared = False

    def _prepare(self, gray, size):
        self.prepare(gray)
        width, height = size
        sx, sy = self.IMAGE_SIZE[0] / width, self.IMAGE_SIZE[1] / height
        points = self.reference_points
        x = (points[:, 0].astype(np.float32) + 0.5) * sx - 0.5
        y = (points[:, 1].astype(np.float32) + 0.5) * sy - 0.5
        queries = np.stack((np.zeros(len(points), dtype=np.float32), y, x), axis=1)
        self._queries = self.torch.tensor(
            queries[None], dtype=self.torch.float32, device=self.device
        )
        self._scale = (sx, sy)
        self._prepared = True

    def _video(self, bgr):
        image = cv2.resize(bgr, self.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(image[:, :, ::-1]).astype(np.float32)
        video = self.torch.from_numpy(rgb).to(self.device)
        return (video[None, None] / 127.5) - 1.0

    def push(self, frame):
        if not self._prepared:
            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            self._prepare(gray, frame.size)
        video = self._video(frame.bgr)
        started = perf_counter()
        try:
            with self.torch.inference_mode():
                if self.state is None:
                    tracks, _, visible_logits, self.state = self.model(
                        video=video, query_points=self._queries
                    )
                else:
                    tracks, _, visible_logits, self.state = self.model(
                        video=video, state=self.state
                    )
        except RuntimeError as exc:
            raise ValueError(f"TAPNext 推理失败：{exc}") from exc
        latency = perf_counter() - started
        # TAPNext returns (y, x) in its 256 x 256 input pixel grid.
        yx = tracks[0, 0].detach().float().cpu().numpy()
        visibility = (visible_logits[0, 0, :, 0] > 0).detach().bool().cpu().numpy()
        sx, sy = self._scale
        x = (yx[:, 1] + 0.5) / sx - 0.5
        y = (yx[:, 0] + 0.5) / sy - 0.5
        points = np.stack((x, y), axis=1)
        return [self.update_from_points(
            frame.time_s, frame.time_s, points, visibility, latency_s=latency
        )]

    def flush(self):
        return []

    def info(self):
        return {
            "name": "tapnext",
            "weights": str(self.weights),
            "device": str(self.device),
            "image_size": list(self.IMAGE_SIZE),
            "visibility": "visible_logits > 0",
        }
