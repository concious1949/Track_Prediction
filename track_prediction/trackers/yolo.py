"""YOLO detector plus ByteTrack vehicle-ID baseline."""

import os
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from .base import TrackerUpdate


class YoloByteTrackTracker:
    """Emit box-bottom-center observations for every tracked vehicle.

    This is the detection-only baseline; points on the car body are not tracked
    yet. Vehicle IDs are ByteTrack IDs and are kept across frames by persist=True.
    """

    streaming = True
    CLASSES = (2, 5, 7)  # COCO car, bus, truck

    def __init__(self, weights, *, device="auto", conf=0.25, classes=None):
        self.weights = Path(weights)
        if not self.weights.is_file():
            raise FileNotFoundError(f"找不到 YOLO 权重文件 {self.weights}。")
        # Keep Ultralytics settings out of the repository when the user's
        # roaming profile is not writable (for example on another machine).
        os.environ.setdefault(
            "YOLO_CONFIG_DIR",
            str(Path(tempfile.gettempdir()) / "track_prediction_ultralytics"),
        )
        try:
            from ultralytics import YOLO
        except ModuleNotFoundError:
            raise
        self.model = YOLO(str(self.weights))
        self.device = self._device(device)
        self.conf = float(conf)
        self.classes = list(self.CLASSES if classes is None else classes)
        self._flushed = False

    @staticmethod
    def _device(value):
        text = str(value or "auto").strip()
        if text in {"", "auto"}:
            return None
        if text.startswith("cuda"):
            try:
                import torch
                if not torch.cuda.is_available():
                    raise ValueError("当前环境检测不到可用的 CUDA 设备。")
            except ModuleNotFoundError:
                pass
            parts = text.split(":", 1)
            return int(parts[1]) if len(parts) == 2 else 0
        if text.isdigit():
            return int(text)
        return text

    def push(self, frame):
        if self._flushed:
            raise RuntimeError("追踪器已 flush，不能继续接收画面。")
        started = perf_counter()
        try:
            results = self.model.track(
                frame.bgr, persist=True, tracker="bytetrack.yaml",
                classes=self.classes, conf=self.conf, verbose=False,
                device=self.device,
            )
        except RuntimeError as exc:
            raise ValueError(f"YOLO/ByteTrack 推理失败：{exc}") from exc
        latency = perf_counter() - started
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return []
        ids = boxes.id.int().cpu().tolist()
        xyxy = boxes.xyxy.float().cpu().numpy()
        confidences = (boxes.conf.float().cpu().numpy()
                       if boxes.conf is not None else np.ones(len(ids)))
        classes = (boxes.cls.int().cpu().tolist()
                   if boxes.cls is not None else [None] * len(ids))
        updates = []
        for i, track_id in enumerate(ids):
            x1, y1, x2, y2 = map(float, xyxy[i])
            points = np.array(
                [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
            )
            updates.append(TrackerUpdate(
                str(int(track_id)), frame.time_s, frame.time_s, points,
                np.ones(4, dtype=bool),
                anchor=((x1 + x2) / 2, y2),
                latency_s=latency, inliers=4,
                note=f"cls={classes[i]} conf={float(confidences[i]):.3f}",
            ))
        updates.sort(key=lambda item: int(item.vehicle_id))
        return updates

    def flush(self):
        self._flushed = True
        return []

    def info(self):
        return {
            "name": "yolo",
            "weights": str(self.weights),
            "device": self.device if self.device is not None else "auto",
            "conf": self.conf,
            "classes": self.classes,
            "tracker": "bytetrack",
            "anchor": "box bottom center",
        }
