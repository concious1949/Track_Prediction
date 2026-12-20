"""OpenCV Zoo YOLOX (640 px, raw COCO heads), one inference per video frame."""

import csv
from pathlib import Path

import cv2
import numpy as np

from .stabilization import save_alignments
from .video import frames

VEHICLES = {2: "car", 5: "bus", 7: "truck"}
DEFAULT_WEIGHTS = Path("weights/object_detection_yolox_2022nov.onnx")


class YoloX:
    def __init__(self, weights=DEFAULT_WEIGHTS):
        if not weights.is_file():
            raise ValueError(f"缺少 YOLOX 权重 {weights}，请按 README 下载。")
        self.net = cv2.dnn.readNetFromONNX(str(weights))
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = 640 // stride
            grids.append(np.indices((side, side))[::-1].reshape(2, -1).T)
            strides.append(np.full((side * side, 1), stride))
        self.grid = np.concatenate(grids)
        self.stride = np.concatenate(strides)

    def __call__(self, image):
        h, w = image.shape[:2]
        scale = 640 / max(w, h)
        small = cv2.resize(image, (round(w * scale), round(h * scale)))
        padded = cv2.copyMakeBorder(small, 0, 640-small.shape[0], 0, 640-small.shape[1],
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        self.net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
        return self.decode(self.net.forward(), w, h, scale)

    def decode(self, output, w, h, scale):
        if output.shape != (1, 8400, 85):
            raise ValueError("模型输出格式不符，请使用 OpenCV Zoo 的 YOLOX 2022nov。")
        p = output[0]
        indices = np.flatnonzero(p[:, 4] >= .12)
        classes = p[indices, 5:].argmax(axis=1)
        scores = p[indices, 4] * p[indices, classes+5]
        valid = np.isin(classes, list(VEHICLES)) & (scores >= .12)
        indices, classes, scores = indices[valid], classes[valid], scores[valid]
        if not len(indices):
            return []
        stride = self.stride[indices] / scale
        center = (p[indices, :2] + self.grid[indices]) * stride
        size = np.exp(p[indices, 2:4]) * stride
        lo = np.maximum(center - size/2, 0)
        hi = np.minimum(center + size/2, [w, h])
        # Suppress duplicate car/truck labels on the same object.
        boxes = np.column_stack((lo, hi-lo))
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), .12, .5)
        return [(VEHICLES[classes[i]], float(scores[i]), *lo[i], *hi[i]) for i in keep
                if np.min(hi[i] - lo[i]) >= 12]


def detect_video(video, scene, stabilizer, detector, folder):
    """Keep a row for every PTS in alignment.csv, even if the detector finds nothing."""
    folder.mkdir(parents=True, exist_ok=True)
    registrations = []
    with (folder / "detections.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["time_s", "category", "score", "left", "top", "right", "bottom"])
        for i, frame in enumerate(frames(video, 0), 1):
            if frame.size != scene.image_size:
                raise ValueError("视频原始分辨率与标定不一致。")
            if registrations and frame.time_s <= registrations[-1].time_s:
                raise ValueError("视频时间戳必须严格递增。")
            registrations.append(stabilizer.register(frame))
            for box in detector(frame.bgr):
                writer.writerow([frame.time_s, *box])
            if i % 150 == 0:
                fp.flush()
                print(f"检测与稳像已处理 {i} 帧，原片 {frame.time_s:.2f} s", flush=True)
    if not registrations:
        raise ValueError("原片没有可解码的视频帧。")
    save_alignments(folder / "alignment.csv", registrations)
    good = sum(r.matrix is not None for r in registrations)
    print(f"检测完成，稳像通过 {good}/{len(registrations)} 帧。", flush=True)
