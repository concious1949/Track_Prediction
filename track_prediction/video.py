"""Decode original frames and collect pixel annotations at their native resolution."""

from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from .geometry import Scene


@dataclass(frozen=True)
class Frame:
    time_s: float
    bgr: np.ndarray

    @property
    def size(self):
        return self.bgr.shape[1], self.bgr.shape[0]


def frames(video: Path, start_s: float, duration_s: float | None = None):
    """Use presentation timestamps relative to the first displayed frame."""
    with av.open(str(video)) as container:
        origin = None
        for raw in container.decode(video=0):
            if raw.pts is None or raw.time_base is None:
                raise ValueError("视频缺少显示时间戳，无法可靠地计算速度。")
            timestamp = raw.pts * raw.time_base
            if origin is None:
                origin = timestamp
            t = float(timestamp - origin)
            if t < start_s:
                continue
            if duration_s is not None and t >= start_s + duration_s:
                break
            yield Frame(t, raw.to_ndarray(format="bgr24"))


def fitted(image, width=1280, height=720):
    h, w = image.shape[:2]
    ratio = min(width / w, height / h, 1)
    if ratio == 1:
        return image, np.ones(2)
    small = cv2.resize(image, (round(w*ratio), round(h*ratio)), interpolation=cv2.INTER_AREA)
    return small, np.array([w / small.shape[1], h / small.shape[0]])


def select_vehicle(frame: Frame):
    view, scale = fitted(frame.bgr)
    title = "Select one vehicle - ENTER: confirm, C: cancel"
    box = cv2.selectROI(title, view, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    if min(box[2:]) < 8:
        raise ValueError("选框太小或已取消。请选择一辆完整可见的车。")
    return tuple(np.rint(np.asarray(box) * np.tile(scale, 2)).astype(int))


def select_scene(frame: Frame, ground_m: np.ndarray) -> Scene:
    view, scale = fitted(frame.bgr)
    title = "Road points - click in order, U: undo, ENTER: save, ESC: cancel"
    selected = []

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < len(ground_m):
            selected.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            canvas = view.copy()
            for i, p in enumerate(selected, 1):
                cv2.circle(canvas, p, 5, (0, 230, 255), -1)
                cv2.putText(canvas, str(i), p, cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
            n = len(selected)
            label = "ENTER to save"
            if n < len(ground_m):
                x, y = ground_m[n]
                label = f"Point {n+1}/{len(ground_m)}: ({x:g}, {y:g}) m"
            cv2.putText(canvas, label, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, .75, (0, 255, 255), 2)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xff
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("已取消标定。")
            if key in (ord("u"), 8) and selected:
                selected.pop()
            if key in (10, 13) and n == len(ground_m):
                return Scene(frame.size, np.asarray(selected) * scale, ground_m)
    finally:
        cv2.destroyAllWindows()
