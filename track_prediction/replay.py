"""Build a portable, frame-indexed replay from a video and track reports."""

import base64
from bisect import bisect_left
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import Scene, project
from .reports import read_tracks
from .video import fitted, frames

EPS = 1e-8
ASSETS = Path(__file__).with_name("player")


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def _matrix(row):
    if row["status"] != "ok":
        return None
    return np.array([[float(row[f"s{i}{j}"]) for j in range(3)] for i in range(3)])


def _road_matrix(scene, width, height):
    lo, hi = scene.ground_m.min(axis=0), scene.ground_m.max(axis=0)
    cx, cy = (lo + hi) / 2
    # Leave some space for the heading and the scale bar.
    scale = min((width-24)/(hi[0]-lo[0]), (height-86)/(hi[1]-lo[1]))
    return np.array([[scale, 0, width/2 - cx*scale],
                     [0, -scale, height/2 + cy*scale], [0, 0, 1]])


def _attach_errors(items, forecasts, vehicle):
    """Reveal a forecast on the first same-segment observation at/after its target.

    Use the exact label from reports.py for targets between frames. Never replace
    it with the later sample or compare an outgoing forecast with today's point.
    """
    times = [f["t"] for f in items]
    horizons = set()
    for row in forecasts:
        if row["vehicle_id"] != vehicle:
            continue
        horizon = float(row["horizon_s"])
        horizons.add(horizon)
        if not row["error_m"]:
            continue
        target, issued = float(row["target_s"]), float(row["time_s"])
        i = bisect_left(times, target - EPS)
        start = bisect_left(times, issued - EPS)
        if (i >= len(items) or start >= len(items) or abs(times[start]-issued) > EPS
                or target <= issued or abs(target-issued-horizon) > EPS):
            raise ValueError("预测时刻与轨迹不一致，请使用同一次运行生成的报告。")
        if items[start]["segment"] != int(row["segment"]):
            raise ValueError("预测记录与起点的轨迹段不相符。")
        while i < len(items) and items[i]["segment"] is None:
            i += 1
        if i == len(items) or items[i]["segment"] != items[start]["segment"]:
            continue
        # Irregular timestamps can put two targets in one frame. Show the newer one.
        existing = items[i]["errors"].get(horizon)
        if existing and existing["target"] > target:
            continue
        predicted = [float(row["pred_x_m"]), float(row["pred_y_m"])]
        observed = [float(row["observed_x_m"]), float(row["observed_y_m"])]
        error = float(row["error_m"])
        if (abs(np.linalg.norm(np.subtract(predicted, observed)) - error) > 1e-5 or
                (abs(times[i]-target) <= EPS and
                 np.linalg.norm(np.subtract(items[i]["xy"], observed)) > 1e-5)):
            raise ValueError("预测误差或观测坐标与状态表不符，请重新生成报告。")
        items[i]["errors"][horizon] = dict(start=start, target=target, predicted=predicted,
                                          observed=observed, distance=error)
    return sorted(horizons)


def _records(folder, scene, stabilized):
    raw = list(read_tracks(folder / "tracks.csv"))
    if not raw or len({o.vehicle_id for o in raw}) != 1:
        raise ValueError("每个回放目录需要一辆车的原始轨迹，请分车导出。")
    if any(a.time_s >= b.time_s for a, b in zip(raw, raw[1:])):
        raise ValueError("回放轨迹时间戳必须严格递增。")
    states = {float(r["time_s"]): r for r in _rows(folder / "states.csv")}
    regfile = folder / "alignment.csv"
    if stabilized is None:
        stabilized = regfile.is_file()
    align = {float(r["time_s"]): r for r in _rows(regfile)} if stabilized else {}
    items, matrices = [], []
    for o in raw:
        t = o.time_s
        if stabilized and t not in align:
            raise ValueError(f"缺少第 {t:g} 秒的稳像记录。")
        mat = _matrix(align[t]) if stabilized else np.eye(3)
        matrices.append(mat)
        item = dict(t=t, uv=[o.u_px, o.v_px], xy=None, speed=None, segment=None,
                    errors={}, lost=mat is None)
        state = states.pop(t, None)
        if state:
            xy = [float(state["x_m"]), float(state["y_m"])]
            if (state["vehicle_id"] != o.vehicle_id or mat is None or
                    np.linalg.norm(project(scene.h @ mat, item["uv"]) - xy) > .001):
                raise ValueError("原始轨迹、标定或稳像记录与状态表不匹配，请检查输出目录。")
            speed = float(state["speed_kmh"]) if state["speed_kmh"] else None
            item.update(xy=xy, speed=speed, segment=int(state["segment"]))
        items.append(item)
    if states:
        raise ValueError("状态表中有找不到原始轨迹的时间戳。")
    horizons = _attach_errors(items, _rows(folder / "forecasts.csv"), raw[0].vehicle_id)
    return items, matrices, horizons


def _clip(video, scene, folder, label, stabilized=None):
    items, matrices, horizons = _records(folder, scene, stabilized)
    # Encode just the displayed pixels. No video seeking in the browser, so even
    # adjacent frames within one GOP can be visited in either direction.
    stream = frames(video, max(0, items[0]["t"]-.001))
    try:
        frame = next(stream, None)
        for i, (item, mat) in enumerate(zip(items, matrices)):
            while frame is not None and frame.time_s < item["t"]-.001:
                frame = next(stream, None)
            if frame is None or abs(frame.time_s-item["t"]) > .001:
                raise ValueError(f"原片中找不到 {item['t']:.4f} 秒对应的帧。")
            if frame.size != scene.image_size:
                raise ValueError("回放原片与标定分辨率不符。")
            left, ratio = fitted(frame.bgr, 960, 600)
            height, width = left.shape[:2]
            if i == 0:
                road_width = round(height * .55)
                canvas = _road_matrix(scene, road_width, height)
            item["uv"] = (np.asarray(item["uv"]) / ratio).tolist()
            if mat is not None:
                hull = project(np.linalg.inv(mat), scene.hull)
                item["hull"] = np.round(hull/ratio, 2).tolist()
                road = cv2.warpPerspective(frame.bgr, canvas @ scene.h @ mat,
                                           (road_width, height))
            else:
                road = np.zeros((height, road_width, 3), np.uint8)
            ok, buf = cv2.imencode(".jpg", np.hstack((left, road)), [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok:
                raise ValueError("回放帧编码失败。")
            item["jpg"] = base64.b64encode(buf).decode("ascii")
            frame = next(stream, None)
    finally:
        stream.close()
    return dict(label=label, frames=items, horizons=horizons, width=width, height=height,
                roadWidth=road_width, scale=canvas[0, 0], offset=canvas[:2, 2].tolist())


def player_template(multi=False):
    """Inline shared controls and the appropriate playback engine."""
    page = (ASSETS / "index.html").read_text(encoding="utf-8")
    css = (ASSETS / "player.css").read_text(encoding="utf-8")
    if multi:
        css += "\n" + (ASSETS / "traffic.css").read_text(encoding="utf-8")
    js = (ASSETS / "common.js").read_text(encoding="utf-8")
    js += "\n" + (ASSETS / ("traffic.js" if multi else "player.js")).read_text(encoding="utf-8")
    return page.replace("{{player.css}}", css).replace("{{player.js}}", js)


def export_replay(video: Path, scene: Scene, folders, output: Path, labels=None,
                  *, title="车辆轨迹回放", stabilized=None):
    if output.suffix.lower() != ".html":
        raise ValueError("回放输出路径应以 .html 结尾。")
    if labels and len(labels) != len(folders):
        raise ValueError("--labels 与 --runs 的数量必须一致。")
    labels = labels or [p.name for p in folders]
    clips = [_clip(video, scene, p, name, stabilized) for p, name in zip(folders, labels)]
    payload = json.dumps(dict(title=title, note=scene.scale_note, clips=clips),
                         ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = player_template()
    page = page.replace("{{data}}", payload.replace("<", "\\u003c"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    print(f"已生成逐帧回放 {output}，共 {sum(len(c['frames']) for c in clips)} 帧。")
