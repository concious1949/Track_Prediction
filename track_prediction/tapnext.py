"""BootsTAPNext online inference, using one independent state per vehicle."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


SIZE = 256


def queries_yx(points, size):
    """OpenCV pixel centres start at 0. TAP uses cell centres starting at 0.5."""
    w, h = size
    q = np.zeros((1, len(points), 3), dtype=np.float32)
    q[0, :, 1:] = (points.reshape(-1, 2)[:, ::-1]+.5) * np.float32([SIZE/h, SIZE/w])
    return q


def original_xy(yx, size):
    return yx[:, ::-1] * (np.float32(size)/SIZE) - .5


@dataclass
class PointStream:
    state: object
    points: np.ndarray
    visible: np.ndarray


class TAPNext:
    """Advance an existing query set or seed a new one on the preceding frame."""

    name = "tapnext"

    def __init__(self, weights, device="auto", *, reseed=False):
        if not Path(weights).is_file():
            raise ValueError(f"缺少 BootsTAPNext 权重 {weights}，请按 README 下载 bootstapnext_ckpt.npz。")
        try:
            import torch
            from tapnet.tapnext.tapnext_torch import TAPNext as Network
            from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint
        except ImportError as exc:
            raise ValueError("请按 README 的 B4 安装 TAPNext 推理包、torchvision 和 einops。") from exc
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("未检测到 CUDA，请检查 PyTorch 安装或改用 --device cpu。")
        self.torch, self.device = torch, device
        self.buffer = deque(maxlen=2)
        self.streams = {}
        self.persistent = not reseed
        self.calls = self.starts = 0
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            model = Network(image_size=(SIZE, SIZE))
            restore_model_from_jax_checkpoint(model, weights)
            self.model = model.eval().to(device)
        except (KeyError, RuntimeError, ValueError) as exc:
            raise ValueError(f"加载 BootsTAPNext 权重或初始化 {device} 失败，{exc}") from exc
        print(f"BootsTAPNext · {device} · {'逐帧重选点' if reseed else '持续追踪'} · {weights}",
              flush=True)

    def push(self, frame):
        if self.buffer and self.size != frame.size:
            raise ValueError("TAPNext 输入画面尺寸发生变化。")
        self.size = frame.size
        small = cv2.resize(frame.bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        pixels = self.torch.from_numpy(rgb).to(device=self.device, dtype=self.torch.float32)
        self.buffer.append(pixels.div_(127.5).sub_(1)[None, None])

    def previous_points(self, key):
        stream = self.streams.get(key)
        return stream.points if stream is not None else None

    def retain(self, accepted):
        """A gap, rejected contact, or failed consensus ends that vehicle's stream."""
        self.streams = {k: s for k, s in self.streams.items() if k in accepted}

    def advance(self, points, *, key=None):
        if len(self.buffer) != 2 or not len(points):
            raise ValueError("TAPNext 需要连续两帧和至少一个查询点。")
        stream = self.streams.get(key)
        torch = self.torch
        with torch.inference_mode():
            if stream is None:
                q = torch.from_numpy(queries_yx(points, self.size)).to(self.device)
                state = self.model(video=self.buffer[0], query_points=q)[-1]
                self.starts += 1
            else:
                if points.shape != stream.points.shape:
                    raise ValueError("TAPNext 持续追踪时查询点数改变，请重新初始化。")
                state = stream.state
            tracks, _, logits, state = self.model(video=self.buffer[1], state=state)
            xy = original_xy(tracks[0, 0].float().cpu().numpy(), self.size)
            visible = (logits[0, 0, :, 0] > 0).cpu().numpy()
        self.calls += 1
        visible &= np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
        visible &= (xy < self.size).all(axis=1)
        xy = xy.reshape(points.shape)
        if self.persistent:
            self.streams[key] = PointStream(state, xy, visible)
        # A reappearing point has no reliable starting point for this particular step.
        return xy, visible if stream is None else visible & stream.visible

    def stats(self):
        cuda = self.torch.cuda
        return dict(device=self.device, torch=self.torch.__version__, calls=self.calls,
                    starts=self.starts, forward_passes=self.starts+self.calls,
                    reseed=not self.persistent, gpu=cuda.get_device_name() if self.device == "cuda" else None,
                    peak_allocated_mib=cuda.max_memory_allocated()/2**20 if self.device == "cuda" else None)
