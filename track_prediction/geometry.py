"""Pixel coordinates (u right, v down) <-> metric coordinates on one road plane."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def points(values) -> np.ndarray:
    xy = np.asarray(values, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or not np.isfinite(xy).all():
        raise ValueError("请提供至少四个有限的二维标定点。")
    return xy


def _normalize(xy):
    center = xy.mean(axis=0)
    distance = np.linalg.norm(xy - center, axis=1).mean()
    if distance < 1e-10:
        raise ValueError("标定点全部重合。")
    scale = np.sqrt(2) / distance
    tx, ty = -center * scale
    transform = np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]])
    return (xy - center) * scale, transform


def homography(image_points, ground_m) -> np.ndarray:
    """Normalized DLT. H maps homogeneous pixel positions to road positions."""
    src, dst = points(image_points), points(ground_m)
    if len(src) != len(dst):
        raise ValueError("图像点与路面点数量不一致。")
    pixels, t_src = _normalize(src)
    ground, t_dst = _normalize(dst)
    rows = []
    for (u, v), (x, y) in zip(pixels, ground):
        rows.append([u, v, 1, 0, 0, 0, -x*u, -x*v, -x])
        rows.append([0, 0, 0, u, v, 1, -y*u, -y*v, -y])
    if np.linalg.matrix_rank(rows) < 8:
        raise ValueError("无法唯一确定单应矩阵，请检查重复点或共线点。")
    # Four correspondences give an 8x9 matrix. We need the ninth right vector.
    _, _, vt = np.linalg.svd(rows, full_matrices=True)
    h = np.linalg.solve(t_dst, vt[-1].reshape(3, 3) @ t_src)
    if np.linalg.matrix_rank(h) != 3:
        raise ValueError("单应矩阵不可逆，请检查点的对应关系。")
    return h


def project(h: np.ndarray, xy) -> np.ndarray:
    """Apply a projective transform to one point or an array of (..., 2) points."""
    p = np.asarray(xy, dtype=float) @ h[:, :2].T + h[:, 2]
    if np.any(np.abs(p[..., 2]) < 1e-10):
        raise ValueError("投影点落在无穷远处，请检查标定范围。")
    return p[..., :2] / p[..., 2:]


def _convex_hull(xy):
    """Monotone chain, returning the vertices counterclockwise."""
    ordered = sorted(set(map(tuple, xy)))

    def half(seq):
        result = []
        for p in seq:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]):
                    break
                result.pop()
            result.append(p)
        return result[:-1]

    return np.array(half(ordered) + half(reversed(ordered)))


@dataclass
class Scene:
    image_size: tuple[int, int]
    image_points: np.ndarray
    ground_m: np.ndarray
    reference_s: float | None = None
    scale_note: str | None = None
    h: np.ndarray = field(init=False, repr=False)
    hull: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if self.reference_s is not None and (not np.isfinite(self.reference_s) or self.reference_s < 0):
            raise ValueError("标定帧时间必须是非负有限值。")
        self.image_size = tuple(self.image_size)
        self.image_points = points(self.image_points)
        self.ground_m = points(self.ground_m)
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("image_size 应为 [宽, 高]。")
        if (self.image_points < 0).any() or (self.image_points >= self.image_size).any():
            raise ValueError("标定点超出原始图像尺寸。")
        self.h = homography(self.image_points, self.ground_m)
        self.hull = _convex_hull(self.image_points)
        w = self.hull @ self.h[2, :2] + self.h[2, 2]
        if w.min() <= 0 <= w.max():
            raise ValueError("标定区域跨越投影奇点，请检查点的顺序。")

    def contains(self, uv) -> bool:
        # Restrict measurements to the convex hull of the calibration points.
        edge = np.roll(self.hull, -1, axis=0) - self.hull
        d = np.asarray(uv) - self.hull
        return bool(np.all(edge[:, 0]*d[:, 1] - edge[:, 1]*d[:, 0] >= -1e-6))

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return cls(data["image_size"], data["image_points"], data["ground_m"],
                   data.get("reference_s"), data.get("scale_note"))

    def save(self, path: Path):
        data = {
            "image_size": self.image_size,
            "image_points": self.image_points.tolist(),
            "ground_m": self.ground_m.tolist(),
        }
        if self.reference_s is not None:
            data["reference_s"] = self.reference_s
        if self.scale_note:
            data["scale_note"] = self.scale_note
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
