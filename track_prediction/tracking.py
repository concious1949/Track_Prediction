"""Per-frame tracking interface and a manual single-vehicle baseline."""

from typing import Protocol

import cv2
import numpy as np

from .motion import Observation
from .video import Frame


class VehicleTracker(Protocol):
    def update(self, frame: Frame) -> Observation:
        """Estimate the road contact point for the selected vehicle."""
        ...


class LostTrack(Exception):
    """Stop the manual track before too few feature points remain."""


class OpticalFlowTracker:
    """Propagate the lower midpoint using sparse LK or an injected point tracker."""

    MIN_POINTS = 5

    def __init__(self, box, vehicle_id="1", *, point_tracker=None):
        self.point_tracker = point_tracker
        self.box = box
        self.vehicle_id = vehicle_id
        self.prev_gray = None

    def _start(self, gray):
        x, y, w, h = self.box
        # Prefer interior car features over road texture near the box edges.
        dx, dy = w // 8, h // 8
        roi = gray[y+dy:y+h-dy, x+dx:x+w-dx]
        features = cv2.goodFeaturesToTrack(roi, maxCorners=120, qualityLevel=.01, minDistance=5)
        if features is None or len(features) < self.MIN_POINTS:
            raise LostTrack("选框中的可用特征点过少，请换一帧或重新选车。")
        self.points = features.reshape(-1, 2) + np.array([x+dx, y+dy], dtype=np.float32)
        self.anchor = np.array([x + w/2, y + h - 1], dtype=float)

    def _advance(self, gray):
        if self.point_tracker is None:
            new, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.points, None, winSize=(21, 21), maxLevel=3
            )
        else:
            new, status = self.point_tracker.advance(self.points)
        if new is None or status is None:
            raise LostTrack("车身点追踪失败。")
        new = new.reshape(-1, 2)
        valid = status.ravel().astype(bool) & np.isfinite(new).all(axis=1)
        if valid.sum() < self.MIN_POINTS:
            raise LostTrack("车辆可见特征点不足。")
        transform, inliers = cv2.estimateAffinePartial2D(
            self.points[valid], new[valid], method=cv2.RANSAC, ransacReprojThreshold=3
        )
        if transform is None or inliers is None or inliers.sum() < self.MIN_POINTS:
            raise LostTrack("跟踪点运动不一致。")
        # Persistent trackers use a fixed slot per query. Use RANSAC to update the
        # anchor but keep the full point order so visibility can recover later.
        if getattr(self.point_tracker, "persistent", False):
            self.points = new
        else:
            self.points = new[valid][inliers.ravel().astype(bool)]
        self.anchor = transform[:, :2] @ self.anchor + transform[:, 2]

    def update(self, frame: Frame) -> Observation:
        if self.point_tracker is not None:
            self.point_tracker.push(frame)
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self._start(gray)
        else:
            self._advance(gray)
        self.prev_gray = gray
        return Observation(frame.time_s, self.vehicle_id, *map(float, self.anchor))
