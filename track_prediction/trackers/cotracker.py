"""CoTracker3 adapters for online sliding windows and offline full clips."""

from collections import deque
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ._torch import resolve_device
from .base import PointTracker, TrackerUpdate


class CoTrackerTracker(PointTracker):
    """Track the ROI's initial points with CoTracker3.

    Frames are resized so that the longer side is at most ``max_side`` before
    entering the model. Coordinates are converted back to the original image
    before the shared similarity-transform anchor update.
    """

    def __init__(self, box, weights, *, mode="online", device="auto",
                 vehicle_id="1", max_side=512):
        super().__init__(box, vehicle_id)
        if mode not in {"online", "offline"}:
            raise ValueError("CoTracker3 模式只能是 online 或 offline。")
        self.mode = mode
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(f"找不到 CoTracker3 权重文件 {self.weights}。")
        try:
            import torch
            from cotracker.predictor import CoTrackerOnlinePredictor, CoTrackerPredictor
        except ModuleNotFoundError:
            raise
        self.torch = torch
        self.device = resolve_device(torch, device)
        self.max_side = max(2, int(max_side))
        self.streaming = mode == "online"
        if mode == "online":
            model = CoTrackerOnlinePredictor(checkpoint=str(self.weights))
            self.step = int(model.step)
            self._frames = deque(maxlen=self.step * 2)
        else:
            model = CoTrackerPredictor(checkpoint=str(self.weights))
            self.step = None
            self._frames = []
        self.model = model.to(self.device).eval()
        self._times = []
        self._emitted = 0
        self._prepared = False
        self._online_ready = False
        self._flushed = False
        self._queries = None
        self._resize = None

    def _prepare(self, gray, size):
        self.prepare(gray)
        width, height = size
        scale = min(1.0, self.max_side / max(width, height))
        small_w, small_h = max(2, round(width * scale)), max(2, round(height * scale))
        self._resize = (width, height, small_w, small_h)
        sx, sy = small_w / width, small_h / height
        points = self.reference_points
        qx = (points[:, 0].astype(np.float32) + 0.5) * sx - 0.5
        qy = (points[:, 1].astype(np.float32) + 0.5) * sy - 0.5
        queries = np.stack((np.zeros(len(points), dtype=np.float32), qx, qy), axis=1)
        self._queries = self.torch.tensor(
            queries[None], dtype=self.torch.float32, device=self.device
        )
        self._prepared = True

    def _small(self, bgr):
        width, height, small_w, small_h = self._resize
        image = bgr
        if (small_w, small_h) != (width, height):
            image = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(image[:, :, ::-1])

    def _tensor(self, frames):
        stack = np.stack(frames, axis=0)
        video = self.torch.from_numpy(stack).to(self.device).float()
        return video.permute(0, 3, 1, 2)[None]

    def _restore(self, tracks):
        """Map (x, y) from the resized frame back to the original image."""
        width, height, small_w, small_h = self._resize
        sx, sy = small_w / width, small_h / height
        tracks = np.asarray(tracks, dtype=np.float32)
        x = (tracks[:, 0] + 0.5) / sx - 0.5
        y = (tracks[:, 1] + 0.5) / sy - 0.5
        return np.stack((x, y), axis=1)

    def _run(self, chunk_frames, available_s):
        video = self._tensor(chunk_frames)
        started = perf_counter()
        try:
            with self.torch.inference_mode():
                tracks, visibility = self.model(
                    video, is_first_step=False, queries=self._queries
                )
        except RuntimeError as exc:
            raise ValueError(f"CoTracker3 推理失败：{exc}") from exc
        latency = perf_counter() - started
        if tracks is None or visibility is None:
            raise ValueError("CoTracker3 没有返回轨迹，请检查初始点和权重。")
        total = len(self._times)
        out_len = int(tracks.shape[1])
        if out_len < total:
            raise ValueError(
                f"CoTracker3 返回了 {out_len} 帧，少于已输入的 {total} 帧。"
            )
        tracks = tracks[0].detach().float().cpu().numpy()
        visibility = visibility[0].detach().bool().cpu().numpy()
        updates = []
        for index in range(self._emitted, total):
            points = self._restore(tracks[index])
            updates.append(self.update_from_points(
                self._times[index], available_s, points, visibility[index],
                latency_s=latency,
            ))
        self._emitted = total
        return updates

    def push(self, frame):
        if self._flushed:
            raise RuntimeError("追踪器已 flush，不能继续接收画面。")
        if not self._prepared:
            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            self._prepare(gray, frame.size)
        self._times.append(frame.time_s)
        small = self._small(frame.bgr)
        self._frames.append(small)
        if self.mode == "offline":
            return []
        total = len(self._times)
        if not self._online_ready:
            video = self._tensor([small])
            try:
                with self.torch.inference_mode():
                    self.model(video, is_first_step=True, queries=self._queries)
            except RuntimeError as exc:
                raise ValueError(f"CoTracker3 初始化失败：{exc}") from exc
            self._online_ready = True
            return []
        if total == self.step * 2 or (
            total > self.step * 2 and (total - self.step * 2) % self.step == 0
        ):
            return self._run(list(self._frames), frame.time_s)
        return []

    def flush(self):
        if self._flushed or not self._times:
            return []
        total = len(self._times)
        if self.mode == "offline":
            self._flushed = True
            video = self._tensor(list(self._frames))
            started = perf_counter()
            try:
                with self.torch.inference_mode():
                    tracks, visibility = self.model(video, queries=self._queries)
            except RuntimeError as exc:
                raise ValueError(f"CoTracker3 离线推理失败：{exc}") from exc
            latency = perf_counter() - started
            if tracks is None or visibility is None:
                raise ValueError("CoTracker3 没有返回离线轨迹，请检查初始点与权重。")
            tracks = tracks[0].detach().float().cpu().numpy()
            visibility = visibility[0].detach().bool().cpu().numpy()
            updates = []
            available_s = self._times[-1]
            for index in range(total):
                updates.append(self.update_from_points(
                    self._times[index], available_s,
                    self._restore(tracks[index]), visibility[index],
                    latency_s=latency,
                ))
            self._emitted = total
            return updates
        if total == self._emitted:
            self._flushed = True
            return []
        if self._emitted == 0:
            chunk = list(self._frames)
            if len(chunk) < self.step:
                chunk += [chunk[-1]] * (self.step - len(chunk))
        else:
            needed = self.step + (total - self._emitted)
            chunk = list(self._frames)[-needed:]
        self._flushed = True
        return self._run(chunk, self._times[-1])

    def info(self):
        return {
            "name": f"cotracker_{self.mode}",
            "weights": str(self.weights),
            "mode": self.mode,
            "device": str(self.device),
            "max_side": self.max_side,
            "step": self.step,
        }
