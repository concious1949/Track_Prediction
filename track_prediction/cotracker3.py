"""Sparse CoTracker3 inference with a bounded, past-only frame buffer."""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .trackers import load_tracker as load_tracker  # compatibility with the original API


class CoTracker3:
    """Predict only the newest frame. Never revise a previously emitted position."""

    name = "cotracker3"
    persistent = False

    def __init__(self, weights, device="auto", context=8):
        if weights is None or not Path(weights).is_file():
            raise ValueError(f"缺少 CoTracker3 离线权重 {weights}，请按 README 下载 scaled_offline.pth。")
        try:
            import torch
            from cotracker.predictor import CoTrackerPredictor
        except ImportError as exc:
            raise ValueError("请按 README 安装 PyTorch 和官方 co-tracker 推理包。") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("未检测到 CUDA，请检查 PyTorch 安装或改用 --device cpu。")
        self.torch, self.device = torch, device
        self.buffer = deque(maxlen=context)
        self.calls = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            model = CoTrackerPredictor(checkpoint=None, offline=True, v2=False, window_len=60)
            state = torch.load(weights, map_location="cpu", weights_only=True)
            model.model.load_state_dict(state.get("model", state), strict=True)
            self.model = model.eval().to(device)
        except RuntimeError as exc:
            raise ValueError(f"无法加载 CoTracker3 离线权重或初始化 {device}，{exc}") from exc
        print(f"{self.name} · {device} · 最近 {context} 帧 · {weights}", flush=True)

    def push(self, frame):
        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        self.buffer.append(self.torch.from_numpy(rgb).permute(2, 0, 1).to(self.device))

    def advance(self, points):
        """All queries belong to the previous frame, in original image pixels."""
        if len(self.buffer) < 2 or not len(points):
            raise ValueError("点追踪需要连续两帧和至少一个查询点。")
        query = np.empty((1, len(points), 3), dtype=np.float32)
        query[0, :, 0] = len(self.buffer) - 2
        query[0, :, 1:] = points.reshape(-1, 2)
        xy, valid = self._predict(query)
        return xy.reshape(points.shape), valid

    def _predict(self, query):
        torch = self.torch
        with torch.inference_mode():
            video = torch.stack(tuple(self.buffer))[None].float()
            tracks, visible = self.model(video, queries=torch.from_numpy(query).to(self.device))
            xy = tracks[0, -1].cpu().numpy()
            mask = visible[0, -1].cpu().numpy().reshape(-1).astype(bool)
        self.calls += 1
        h, w = video.shape[-2:]
        valid = mask & np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
        valid &= (xy[:, 0] < w) & (xy[:, 1] < h)
        return xy, valid

    def stats(self):
        cuda = self.torch.cuda
        return dict(device=self.device, torch=self.torch.__version__, calls=self.calls,
                    context=self.buffer.maxlen, gpu=cuda.get_device_name() if self.device == "cuda" else None,
                    peak_allocated_mib=cuda.max_memory_allocated()/2**20 if self.device == "cuda" else None)


class _PointHistory:
    """Retain one committed result per frame, with stable point indices."""

    def __init__(self, points, context):
        self.samples = deque(maxlen=context - 1)
        self.samples.append((points, np.ones(len(points), dtype=bool)))
        self.steps = 0

    def queries(self, length):
        # Keep a fixed reference until it leaves the window. At 8 frames,
        # the nominal reference advances by 4, anchoring on frames 0, 4, 8...
        overlap = self.samples.maxlen
        stride = (overlap + 1) // 2
        start = self.steps + 1 - len(self.samples)
        anchor = ((start + stride - 1) // stride) * stride - start
        # Use the nearest visible sample if this particular point was obscured
        # at the boundary. Never send an invisible or out-of-frame seed.
        valid = np.stack([mask for _, mask in self.samples])
        indices = np.flatnonzero(valid.any(axis=0))
        order = np.argsort(np.abs(np.arange(len(valid)) - anchor), kind="stable")
        chosen = order[valid[order][:, indices].argmax(axis=0)]
        xy = np.stack([p.reshape(-1, 2) for p, _ in self.samples])
        q = np.empty((len(indices), 3), np.float32)
        q[:, 0] = length - 1 - len(self.samples) + chosen
        q[:, 1:] = xy[chosen, indices]
        return indices, q

    def commit(self, indices, xy, visible):
        last, was_visible = self.samples[-1]
        points = np.full(last.shape, np.nan, dtype=np.float32)
        mask = np.zeros(len(last), dtype=bool)
        points.reshape(-1, 2)[indices] = xy
        mask[indices] = visible
        self.samples.append((points, mask))
        self.steps += 1
        return points, mask & was_visible


class LongCoTracker3(CoTracker3):
    """Causal tracking with overlapping anchors and a joint query batch per frame."""

    name = "cotracker3-long"
    persistent = True

    def __init__(self, weights, device="auto", context=8):
        if context < 3:
            raise ValueError("跨窗口追踪至少需要 3 帧。")
        super().__init__(weights, device, context)
        self.streams = {}
        self.starts = self.updates = self.longest = self.multi_frame = 0

    def previous_points(self, key):
        stream = self.streams.get(key)
        return stream.samples[-1][0] if stream is not None else None

    def retain(self, accepted):
        self.streams = {k: v for k, v in self.streams.items() if k in accepted}

    def advance_many(self, seeds):
        if len(self.buffer) < 2 or not seeds:
            raise ValueError("点追踪需要连续两帧和至少一个查询点。")
        groups, batches = {}, []
        for key, points in seeds.items():
            if key not in self.streams:
                self.streams[key] = _PointHistory(points, self.buffer.maxlen)
                self.starts += 1
            stream = self.streams[key]
            if points.shape != stream.samples[-1][0].shape:
                raise ValueError("跨窗口追踪时点集发生变化，请重置对应车辆。")
            indices, q = stream.queries(len(self.buffer))
            groups[key] = indices
            batches.append(q)
            self.multi_frame += int(np.any(q[:, 0] < len(self.buffer) - 2))
        query = np.concatenate(batches)
        if len(query):
            xy, visible = self._predict(query[None])
        else:
            xy, visible = np.empty((0, 2), np.float32), np.empty(0, bool)
        results = {}
        offset = 0
        for key, indices in groups.items():
            stream = self.streams[key]
            end = offset + len(indices)
            results[key] = stream.commit(indices, xy[offset:end], visible[offset:end])
            self.longest = max(self.longest, stream.steps)
            self.updates += 1
            offset = end
        return results

    def advance(self, points, *, key=None):
        return self.advance_many({key: points})[key]

    def stats(self):
        return dict(super().stats(), starts=self.starts, updates=self.updates,
                    multi_frame_updates=self.multi_frame, longest_steps=self.longest,
                    anchor_stride=self.buffer.maxlen // 2)
