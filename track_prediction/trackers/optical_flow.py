"""Sparse Lucas-Kanade optical-flow tracker behind the common interface."""

from time import perf_counter

import cv2
import numpy as np

from ..motion import Observation
from .base import (
    MIN_POINTS,
    LostTrack,
    TrackerUpdate,
    advance_anchor,
    box_anchor,
    select_features,
)


class OpticalFlowTracker:
    """Propagate the lower midpoint of a vehicle ROI with sparse LK flow."""

    MIN_POINTS = MIN_POINTS
    streaming = True

    def __init__(self, box, vehicle_id="1"):
        self.box = box
        self.vehicle_id = vehicle_id
        self.prev_gray = None
        self.points = None
        self.reference_points = None
        self.anchor = box_anchor(box)

    def _start(self, gray):
        self.points = select_features(gray, self.box, min_points=self.MIN_POINTS)
        self.reference_points = self.points.copy()

    def push(self, frame):
        started = perf_counter()
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self._start(gray)
            self.prev_gray = gray
            return [TrackerUpdate(
                self.vehicle_id, frame.time_s, frame.time_s,
                self.points.copy(), np.ones(len(self.points), dtype=bool),
                anchor=tuple(map(float, self.anchor)),
                latency_s=perf_counter() - started,
                inliers=len(self.points), note="initial",
            )]
        new, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, self.points, None, winSize=(21, 21), maxLevel=3
        )
        if new is None or status is None:
            raise LostTrack("光流计算失败。")
        new = new.reshape(-1, 2)
        valid = status.ravel().astype(bool) & np.isfinite(new).all(axis=1)
        if valid.sum() < self.MIN_POINTS:
            raise LostTrack("车辆可见特征点不足。")
        updated, inliers = advance_anchor(
            self.anchor, self.points, new, valid,
            min_points=self.MIN_POINTS, reprojection_threshold=3.0,
        )
        if updated is None:
            raise LostTrack("跟踪点运动不一致。")
        self.points = new[inliers]
        self.anchor = updated
        self.prev_gray = gray
        return [TrackerUpdate(
            self.vehicle_id, frame.time_s, frame.time_s, new, valid,
            anchor=tuple(map(float, updated)),
            latency_s=perf_counter() - started,
            inliers=int(np.count_nonzero(inliers)),
        )]

    def flush(self):
        return []

    def update(self, frame) -> Observation:
        """Backward-compatible single-observation entry point."""
        result = self.push(frame)[0]
        return Observation(result.time_s, result.vehicle_id,
                           float(result.anchor[0]), float(result.anchor[1]))

    def info(self):
        return {"name": "optical_flow", "max_corners": 120,
                "min_points": self.MIN_POINTS}
