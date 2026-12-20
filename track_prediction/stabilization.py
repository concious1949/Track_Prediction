"""Register each video frame directly to the calibration frame."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .geometry import project
from .motion import Observation
from .video import Frame, frames


@dataclass(frozen=True)
class Alignment:
    time_s: float
    reference_s: float
    matrix: np.ndarray | None
    status: str
    matches: int
    inliers: int = 0
    median_px: float | None = None
    check_count: int = 0
    check_before_px: float | None = None
    check_after_px: float | None = None

    def transform(self, obs: Observation):
        if self.matrix is None:
            return None
        u, v = project(self.matrix, [obs.u_px, obs.v_px])
        return Observation(obs.time_s, obs.vehicle_id, float(u), float(v))


def save_alignments(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "reference_s", "status", "matches", "inliers",
                         "median_px", "check_count", "check_before_px", "check_after_px",
                         *[f"s{i}{j}" for i in range(3) for j in range(3)]])
        for r in rows:
            matrix = [None]*9 if r.matrix is None else r.matrix.ravel()
            writer.writerow([r.time_s, r.reference_s, r.status, r.matches, r.inliers,
                             r.median_px, r.check_count, r.check_before_px, r.check_after_px,
                             *matrix])


def _mask(shape, rectangles):
    if not isinstance(rectangles, list) or not all(isinstance(r, list) for r in rectangles):
        raise ValueError("稳像区域应为矩形列表，每个矩形含四个整数。")
    mask = np.zeros(shape, np.uint8)
    for rect in rectangles:
        if len(rect) != 4 or not all(isinstance(v, int) for v in rect):
            raise ValueError("稳像区域需写为 [左, 上, 右, 下] 的整数像素坐标。")
        x, y, u, v = rect
        if not (0 <= x < u <= shape[1] and 0 <= y < v <= shape[0]):
            raise ValueError("稳像区域超出画面或坐标顺序有误。")
        mask[y:v, x:u] = 255
    return mask


def _features(gray, mask, count):
    pts = cv2.goodFeaturesToTrack(gray, count, .005, 7, mask=mask)
    return np.empty((0, 1, 2), np.float32) if pts is None else pts


def _spread(pts, size):
    return cv2.contourArea(cv2.convexHull(pts)) / (size[0] * size[1])


class Stabilizer:
    """Follow reference corners in both directions and reject unreliable frames."""

    def __init__(self, reference: Frame, regions=None):
        self.size = reference.size
        self.time_s = reference.time_s
        self.gray = cv2.cvtColor(reference.bgr, cv2.COLOR_BGR2GRAY)
        regions = {} if regions is None else regions
        if not isinstance(regions, dict) or set(regions) - {"background", "check"}:
            raise ValueError("稳像区域 JSON 仅支持 background 和 check。")
        check = _mask(self.gray.shape, regions.get("check", []))
        background = _mask(self.gray.shape, regions.get("background", [[0, 0, *self.size]]))
        # Hold out the control features, including the area used by their LK windows.
        background[cv2.dilate(check, np.ones((29, 29), np.uint8)) > 0] = 0
        pts = _features(self.gray, background, 600)
        if len(pts) < 12 or _spread(pts, self.size) < .03:
            raise ValueError("稳像参考点太少或过于集中，请选纹理丰富、分散的固定背景。")
        self.n = len(pts)
        self.points = np.concatenate([pts, _features(self.gray, check, 100)])

    def register(self, frame: Frame, initial=None) -> Alignment:
        if frame.size != self.size:
            raise ValueError("稳像参考帧与当前帧的分辨率不同。")
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        lk = dict(winSize=(27, 27), maxLevel=3)
        guess = back_guess = None
        if initial is not None:
            # Seed the forward and reverse searches after a large camera pan.
            guess = cv2.perspectiveTransform(self.points, initial)
            back_guess = self.points.copy()
            lk.update(maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        cur, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, guess, **lk)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, cur, back_guess, **lk)
        valid = forward.ravel().astype(bool) & reverse.ravel().astype(bool)
        valid &= np.linalg.norm(back - self.points, axis=2).ravel() < 1.0
        train = valid & (np.arange(len(valid)) < self.n)
        n = int(train.sum())

        def failed(reason, count=0):
            return Alignment(frame.time_s, self.time_s, None, reason, n, count)

        if n < 12:
            return failed("few_matches")
        src, dst = cur[train], self.points[train]
        mat, keep = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if mat is None or not np.isfinite(mat).all():
            return failed("no_transform")
        keep = keep.ravel().astype(bool)
        k = int(keep.sum())
        if k < max(12, .5*n) or _spread(dst[keep], self.size) < .03:
            return failed("weak_consensus", k)

        # No fold, pole or implausible zoom inside a nominally fixed camera view.
        w, h = self.size
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        if np.min(corners @ mat[2, :2] + mat[2, 2]) <= 1e-6:
            return failed("singular", k)
        warped = cv2.perspectiveTransform(corners[:, None], mat)
        ratio = cv2.contourArea(warped, oriented=True) / (w*h)
        lengths = np.linalg.norm(np.roll(warped[:, 0], -1, axis=0) - warped[:, 0], axis=1)
        factors = lengths / [w, h, w, h]
        if (not .65 < ratio < 1.5 or not cv2.isContourConvex(warped)
                or np.any(factors < .6) or np.any(factors > 1.6)):
            return failed("bad_geometry", k)

        def residual(a, b):
            return float(np.median(np.linalg.norm(a - b, axis=2)))

        error = residual(cv2.perspectiveTransform(src[keep], mat), dst[keep])
        if error > 1.25:
            return failed("large_error", k)
        test = valid & ~train
        before = after = None
        if test.any():
            before = residual(cur[test], self.points[test])
            after = residual(cv2.perspectiveTransform(cur[test], mat), self.points[test])
        status = "ok"
        if test.sum() >= 8 and after > 3.0:
            mat, status = None, "bad_check"
        return Alignment(frame.time_s, self.time_s, mat, status, n, k, error,
                         int(test.sum()), before, after)


class PanStabilizer:
    """Reacquire a displaced reference, then refine against fixed reference pixels."""

    def __init__(self, base):
        self.base = base
        self.seed = None
        self.sift = cv2.SIFT_create(nfeatures=2300)
        self.keys, self.desc = self.sift.detectAndCompute(base.gray, None)

    def _match(self, frame):
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        keys, desc = self.sift.detectAndCompute(gray, None)
        if self.desc is None or desc is None or len(keys) < 2:
            return None
        pairs = cv2.BFMatcher().knnMatch(self.desc, desc, k=2)
        pts = [(self.keys[a.queryIdx].pt, keys[a.trainIdx].pt)
               for a, b in pairs if a.distance < .72*b.distance]
        if len(pts) < 16:
            return None
        src, dst = np.float32(pts).transpose(1, 0, 2)
        seed, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2.5)
        if seed is None or not np.isfinite(seed).all() or mask.sum() < 16:
            return None
        return seed

    def register(self, frame):
        # The previous result only initializes LK. Never accumulate homographies.
        result = self.base.register(frame, self.seed)
        if result.matrix is None:
            seed = self._match(frame)
            if seed is not None:
                result = self.base.register(frame, seed)
        if result.matrix is not None:
            self.seed = np.linalg.inv(result.matrix)
        return result


def make_stabilizer(video, scene, reference_s, regions_path):
    saved = scene.reference_s if scene is not None else None
    if saved is not None and reference_s is not None and abs(reference_s-saved) > 1e-6:
        raise ValueError("稳像参考时刻与标定文件不一致，请使用标定时的原帧。")
    t = saved if saved is not None else reference_s
    if t is None:
        raise ValueError("请用 --reference 指明标定帧秒数，或使用带 reference_s 的标定文件。")
    stream = frames(video, t)
    try:
        reference = next(stream, None)
    finally:
        stream.close()
    if reference is None:
        raise ValueError("未找到稳像参考帧。")
    if scene is not None and scene.image_size != reference.size:
        raise ValueError("稳像参考帧与标定分辨率不同。")
    regions = json.loads(regions_path.read_text(encoding="utf-8-sig")) if regions_path else None
    return Stabilizer(reference, regions)


def align_tracks(video, observations, stabilizer):
    """Join raw CSV rows to video PTS, registering a shared frame only once."""
    by_time = {}
    previous = {}
    for obs in observations:
        if obs.time_s <= previous.get(obs.vehicle_id, -np.inf):
            raise ValueError(f"车辆 {obs.vehicle_id} 时间戳没有严格递增。")
        previous[obs.vehicle_id] = obs.time_s
        by_time.setdefault(obs.time_s, []).append(obs)
    if not by_time:
        raise ValueError("没有轨迹可对齐。")
    stream = frames(video, max(0, min(by_time) - .001))
    aligned, diagnostics = [], []
    try:
        frame = next(stream, None)
        for t in sorted(by_time):
            while frame is not None and frame.time_s < t - .001:
                frame = next(stream, None)
            if frame is None or abs(frame.time_s - t) > .001:
                raise ValueError(f"找不到 {t:g} 秒对应的原片帧，请检查轨迹时间戳和视频。")
            result = stabilizer.register(frame)
            diagnostics.append(result)
            if result.matrix is not None:
                aligned.extend(result.transform(o) for o in by_time[t])
            frame = next(stream, None)
    finally:
        stream.close()
    return aligned, diagnostics


def save_results(folder, aligned, diagnostics):
    from .reports import save_tracks

    save_tracks(folder / "tracks_aligned.csv", aligned)
    save_alignments(folder / "alignment.csv", diagnostics)
    count = sum(r.matrix is not None for r in diagnostics)
    print(f"稳像通过 {count}/{len(diagnostics)} 帧，保留 {len(aligned)} 条观测。")
