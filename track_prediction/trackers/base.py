"""Shared tracker protocol, point selection and ground-point geometry."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from ..motion import Observation

if TYPE_CHECKING:
    from ..video import Frame


MIN_POINTS = 5


class LostTrack(Exception):
    """Stop a manual track before too few reliable feature points remain."""


@dataclass(frozen=True)
class TrackerUpdate:
    """One estimate for one vehicle, tied to a source-video frame.

    ``time_s`` is the frame that the estimate describes, while ``available_s``
    is the newest video frame the tracker had seen when it generated the
    estimate. Window models can therefore emit an old frame after a delay.
    """

    vehicle_id: str
    time_s: float
    available_s: float
    points: np.ndarray
    visibility: np.ndarray
    anchor: tuple[float, float] | None = None
    latency_s: float | None = None
    inliers: int | None = None
    note: str = ""

    @property
    def visible_points(self) -> int:
        return int(np.count_nonzero(self.visibility))

    def observation(self) -> Observation | None:
        if self.anchor is None:
            return None
        return Observation(self.time_s, self.vehicle_id,
                           float(self.anchor[0]), float(self.anchor[1]))


class Tracker(Protocol):
    """Push source frames, then flush the final incomplete window."""

    streaming: bool

    def push(self, frame: "Frame") -> list[TrackerUpdate]:
        ...

    def flush(self) -> list[TrackerUpdate]:
        ...


def box_anchor(box) -> np.ndarray:
    """Lower midpoint of a vehicle ROI, used as the initial road contact point."""
    x, y, w, h = box
    return np.array([x + w / 2, y + h - 1], dtype=float)


def select_features(gray, box, *, min_points=MIN_POINTS, max_corners=120,
                    min_distance=5, margin_divisor=8) -> np.ndarray:
    """Pick textured points inside the ROI, away from its edges."""
    x, y, w, h = (int(v) for v in box)
    dx, dy = w // margin_divisor, h // margin_divisor
    roi = gray[y + dy:y + h - dy, x + dx:x + w - dx]
    if roi.size == 0:
        raise LostTrack("选框中的可用特征点过少，请换一帧或重新选车。")
    features = cv2.goodFeaturesToTrack(
        roi, maxCorners=max_corners, qualityLevel=.01, minDistance=min_distance
    )
    if features is None or len(features) < min_points:
        raise LostTrack("选框中的可用特征点过少，请换一帧或重新选车。")
    return (features.reshape(-1, 2) + np.array([x + dx, y + dy], dtype=np.float32)).astype(np.float32)


def advance_anchor(anchor, reference, current, visible, *, min_points=MIN_POINTS,
                   reprojection_threshold=3.0):
    """Estimate a similarity transform and apply it to the anchor.

    Returns ``(new_anchor, inlier_mask)``. ``new_anchor`` is ``None`` when the
    visible points cannot support a reliable RANSAC fit.
    """
    reference = np.asarray(reference, dtype=np.float32).reshape(-1, 2)
    current = np.asarray(current, dtype=np.float32).reshape(-1, 2)
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    if not (len(reference) == len(current) == len(visible)):
        raise ValueError("特征点、当前位置与可见性数量不一致。")
    valid = visible & np.isfinite(current).all(axis=1)
    inliers = np.zeros(len(current), dtype=bool)
    if int(valid.sum()) < min_points:
        return None, inliers
    transform, fitted = cv2.estimateAffinePartial2D(
        reference[valid], current[valid],
        method=cv2.RANSAC, ransacReprojThreshold=reprojection_threshold,
    )
    if transform is None or fitted is None:
        return None, inliers
    accepted = fitted.ravel().astype(bool)
    inliers[valid] = accepted
    if int(accepted.sum()) < min_points:
        return None, inliers
    updated = transform[:, :2] @ np.asarray(anchor, dtype=float) + transform[:, 2]
    if not np.isfinite(updated).all():
        return None, inliers
    return updated, inliers


class PointTracker:
    """Shared query handling for trackers that follow points on the vehicle."""

    MIN_POINTS = MIN_POINTS
    streaming = True
    RANSAC_THRESHOLD = 3.0

    def __init__(self, box, vehicle_id="1", min_points=MIN_POINTS):
        self.box = tuple(int(v) for v in box)
        self.vehicle_id = vehicle_id
        self.min_points = min_points
        self.reference_points = None
        self._initial_anchor = box_anchor(self.box)
        self.anchor = self._initial_anchor.copy()
        self._first_emitted = False

    def prepare(self, gray):
        if self.reference_points is None:
            self.reference_points = select_features(
                gray, self.box, min_points=self.min_points
            )
        return self.reference_points

    def update_from_points(self, time_s, available_s, points, visibility,
                           latency_s=None, note=""):
        """Update the anchor from the points of one source frame."""
        if self.reference_points is None:
            raise ValueError("尚未从首帧提取特征点。")
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        visibility = np.asarray(visibility, dtype=bool).reshape(-1)
        if len(points) != len(self.reference_points):
            raise ValueError(
                f"追踪器返回了 {len(points)} 个点，但初始特征点有 {len(self.reference_points)} 个。"
            )
        if not self._first_emitted:
            # The first emitted frame is the query frame, so its anchor is the
            # original ROI anchor rather than a RANSAC estimate.
            self._first_emitted = True
            return TrackerUpdate(
                self.vehicle_id, time_s, available_s, points, visibility,
                anchor=tuple(map(float, self.anchor)),
                latency_s=latency_s, inliers=int(np.count_nonzero(visibility)),
                note=note,
            )
        new_anchor, inliers = advance_anchor(
            self._initial_anchor, self.reference_points, points, visibility,
            min_points=self.min_points, reprojection_threshold=self.RANSAC_THRESHOLD,
        )
        if new_anchor is not None:
            self.anchor = new_anchor
        return TrackerUpdate(
            self.vehicle_id, time_s, available_s, points, visibility,
            anchor=None if new_anchor is None else tuple(map(float, new_anchor)),
            latency_s=latency_s, inliers=int(np.count_nonzero(inliers)),
            note=note or ("" if new_anchor is not None else "可靠特征点不足"),
        )
