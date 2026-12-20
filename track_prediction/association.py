"""Associate YOLOX detections over time. No synthetic points on missed frames."""

import csv
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .geometry import project


@dataclass(frozen=True)
class Box:
    t: float
    category: str
    score: float
    rect: np.ndarray  # x1, y1, x2, y2 in the original video

    @property
    def foot(self):
        l, _, r, b = self.rect
        return np.array([(l + r) / 2, b - 1])


def detections_by_time(path):
    result = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != ["time_s", "category", "score", "left", "top", "right", "bottom"]:
            raise ValueError("检测文件缺少列。")
        for t, category, conf, *coords in reader:
            t = float(t)
            result[t].append(Box(t, category, float(conf), np.array(coords, float)))
    return result


def _predict(history, t):
    last = history[-1]
    first = history[0]
    elapsed = last.t - first.t
    if elapsed < .06:
        return last.rect
    # Estimate centre motion and expansion. Avoid large extrapolation after a miss.
    return last.rect + (last.rect - first.rect) * min(1.75, (t-last.t) / elapsed)


def _overlap(pred, rect):
    lo, hi = np.maximum(pred[:2], rect[:2]), np.minimum(pred[2:], rect[2:])
    if np.any(hi <= lo):
        return 0.
    common = np.prod(hi-lo)
    return common / (np.prod(pred[2:]-pred[:2]) + np.prod(rect[2:]-rect[:2]) - common)


class Associator:
    """Greedy one-to-one matching, first strong detections then weak recoveries."""

    def __init__(self, max_gap=.5, threshold=.38):
        self.active = {}
        self.max_gap = max_gap
        self.threshold = threshold
        self.serial = 0

    def update(self, t, boxes):
        self.active = {k: h for k, h in self.active.items() if t-h[-1].t <= self.max_gap}
        predictions = {k: _predict(h, t) for k, h in self.active.items()}
        matched, used = {}, set()
        for strong in (True, False):
            candidates = []
            for k, rect in predictions.items():
                if k in matched:
                    continue
                age = t - self.active[k][-1].t
                for j, box in enumerate(boxes):
                    if (box.score >= self.threshold) != strong:
                        continue
                    iou = _overlap(rect, box.rect)
                    if iou >= (.19 if strong else .33):
                        candidates.append((iou - age*.3, k, j))
            for _, k, j in sorted(candidates, reverse=True):
                if j not in used and k not in matched:
                    matched[k] = boxes[j]
                    used.add(j)
        for j, box in enumerate(boxes):
            if j in used or box.score < self.threshold:
                continue
            self.serial += 1
            matched[self.serial] = box
            self.active[self.serial] = deque(maxlen=7)
        for k, box in matched.items():
            self.active[k].append(box)
        return matched


def associate(times, detections, min_hits=4):
    """Remove unconfirmed tracklets offline. ID counts are not traffic counts."""
    tracker = Associator()
    tracks = defaultdict(list)
    result = {t: {} for t in times}
    if not detections.keys() <= result.keys():
        raise ValueError("检测与稳像文件的时间戳不匹配。")
    for t in times:
        for k, b in tracker.update(t, detections.get(t, [])).items():
            tracks[k].append(b)
    serial = 0
    for boxes in tracks.values():
        if (len(boxes) < min_hits or sum(b.score >= .5 for b in boxes) < 3
                or max(max(b.rect[2:]-b.rect[:2]) for b in boxes) < 40):
            continue
        serial += 1
        for b in boxes:
            result[b.t][str(serial)] = b
    return result


def _registered(box, matrix):
    """Box centre and extent expressed in one fixed view, even during a pan."""
    x, y, r, b = box.rect
    corners = project(matrix, [[x, y], [r, y], [r, b], [x, b]])
    return np.r_[box.t, corners.mean(0), np.ptp(corners, axis=0)]


def _endpoint(samples, end):
    if len(samples) < 4:
        return None
    ref = samples[-1 if end else 0, 0]
    window = samples[np.abs(samples[:, 0]-ref) <= .45]
    if len(window) < 4 or np.ptp(window[:, 0]) < .09:
        return None
    mid = window[:, 0].mean()
    dt = window[:, 0] - mid
    velocity = dt @ window[:, 1:3] / (dt @ dt)
    return mid, window[:, 1:3].mean(0), velocity, np.median(window[:, 3:], axis=0)


def _cost(before, after, middle):
    """Meet halfway across an occlusion, normalizing distance by box dimensions."""
    if before is None or after is None:
        return None
    t0, p0, v0, size0 = before
    t1, p1, v1, size1 = after
    if t1-t0 > 1.35 or np.min([size0, size1]) < 1:
        return None
    size = (size0+size1)/2
    predicted0 = p0 + (middle-t0)*v0
    predicted1 = p1 + (middle-t1)*v1
    distance = np.linalg.norm((predicted0-predicted1)/size)
    direction = v0 @ v1 / max(1.e-8, np.linalg.norm(v0)*np.linalg.norm(v1))
    change = np.max(np.abs(np.log(size1/size0)))
    if distance > .5 or change > .75 or direction < .8:
        return None
    if min(v0 @ (p1-p0), v1 @ (p1-p0)) <= 0:
        return None
    return distance + .2*change + .3*(1-direction)


def _background(samples, boxes):
    """Conservatively remove small, weak, persistent detections on fixed objects."""
    if len(samples) < 20 or samples[-1, 0]-samples[0, 0] < 1.2:
        return False
    med, high = np.percentile([b.score for b in boxes], [50, 90])
    spread = np.ptp(np.percentile(samples[:, 1:3], [10, 90], axis=0), axis=0)
    return (med < .35 and high < .52 and np.linalg.norm(spread) < 55
            and np.max(np.median(samples[:, 3:], axis=0)) < 60
            and np.median([b.rect[0] for b in boxes]) > 4)


def reconnect(tracks, matrices, log_path=None):
    """Offline ID reconciliation. Never fill gaps or alter measured coordinates."""
    by_id = defaultdict(list)
    for t, row in tracks.items():
        for k, box in row.items():
            by_id[k].append(box)
    removed, heads, tails = set(), {}, {}
    for k, boxes in by_id.items():
        sample = np.array([_registered(b, matrices[b.t]) for b in boxes
                           if matrices[b.t] is not None])
        if _background(sample, boxes):
            removed.add(k)
            continue
        heads[k] = _endpoint(sample, False)
        tails[k] = _endpoint(sample, True)

    outgoing, incoming = defaultdict(list), defaultdict(list)
    for i, before in tails.items():
        end = by_id[i][-1].t
        for j, after in heads.items():
            start = by_id[j][0].t
            if not 0 < start-end <= .7:
                continue
            cost = _cost(before, after, (end+start)/2)
            if cost is not None:
                outgoing[i].append((cost, j))
                incoming[j].append((cost, i))

    def unique(options):
        ranked = sorted(options)
        if ranked and (len(ranked) == 1 or ranked[1][0]-ranked[0][0] > .12):
            return ranked[0][1]
        return None

    parent = {}
    audit = []
    for i in sorted(outgoing, key=lambda k: by_id[k][-1].t):
        j = unique(outgoing[i])
        if j is not None and unique(incoming[j]) == i:
            parent[j] = parent.get(i, i)
            audit.append(["join", i, j, parent[j], by_id[i][-1].t, by_id[j][0].t])
    for k in sorted(removed):
        audit.append(["weak_static", k, "", "", by_id[k][0].t, by_id[k][-1].t])
    if log_path:
        with log_path.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(["action", "before_id", "after_id", "final_id", "from_s", "to_s"])
            writer.writerows(audit)
    result = {}
    for t, row in tracks.items():
        result[t] = {parent.get(k, k): b for k, b in row.items() if k not in removed}
    return result
