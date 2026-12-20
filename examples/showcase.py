"""Build a portable dual-road video player from the saved 4 x 4 experiment."""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np

from examples.compare_trackers import read_json, rows
from examples.motion_grid import HORIZONS, MODELS, TRACKERS, calibration, summarize_grid
from track_prediction.geometry import project
from track_prediction.multi import MeasurementRoad, read_registration
from track_prediction.preview import PreviewWriter
from track_prediction.traffic_view import TrafficView, _smooth_boxes
from track_prediction.video import frames

ZONES = ("calibrated", "main")
CASES = [f"{t}_{m}" for t in TRACKERS for m in MODELS]
ASSETS = Path(__file__).resolve().parent.parent/"track_prediction"/"player"


def geometry(folder, source):
    scenes = calibration(source)
    matrices = [read_registration(folder/file) for file in ("alignment.csv", "alignment_main.csv")]
    ticks = list(matrices[0])
    if ticks != list(matrices[1]) or ticks != sorted(set(ticks)):
        raise ValueError("两路稳像时间轴不一致。")
    road = MeasurementRoad(scenes["calibrated"], main=scenes["main"], main_matrices=matrices[1])
    view = TrafficView(road, HORIZONS[0])
    # Each road has an independent world origin. The two panels share a pixels/metre ratio.
    transforms = [[None if series[t] is None else scenes[z].h @ series[t]
                   for z, series in zip(ZONES, matrices)] for t in ticks]
    return view, ticks, transforms


def render(video, output, view, ticks, transforms):
    """One silent, annotation-free stream. All 16 overlays share the very same frames."""
    writer = PreviewWriter(output)
    base = np.full_like(view.ground, (33, 23, 15))
    masks = []
    for mapping, zone, mask, _ in view.layers:
        poly = np.rint(project(mapping, zone)).astype(np.int32)
        masks.append((mapping, mask, poly))
    try:
        for i, (f, t, pair) in enumerate(zip(frames(video, 0), ticks, transforms, strict=True)):
            if f.time_s != t or f.size != (view.w, view.h):
                raise ValueError(f"原片第 {i+1} 帧与实验不符。")
            panel = base.copy()
            for h, (mapping, mask, poly) in zip(pair, masks):
                if h is None:
                    continue
                texture = cv2.warpPerspective(f.bgr, mapping @ h, (view.panel, view.h))
                cv2.copyTo(cv2.addWeighted(texture, .70, base, .30, 0), mask, panel)
                cv2.polylines(panel, [poly], True, (114, 95, 70), 1, cv2.LINE_AA)
            writer.write(t, np.hstack((f.bgr, panel)))
            if i % 600 == 0:
                print(f"双路俯视投影 {i+1}/{len(ticks)}", flush=True)
    finally:
        writer.close()


def prepare_movie(video, folder, grid, source, view, ticks, transforms):
    if video.name != source["file"] or video.stat().st_size != source["bytes"]:
        raise ValueError("请使用当初提取轨迹的原片。")
    dest, stamp = grid/"projection.mp4", grid/"projection.json"
    digest = hashlib.sha256(b"dual-road-v1")
    for f in (video, folder/"source.json", folder/"alignment.csv", folder/"alignment_main.csv"):
        digest.update(f.read_bytes())
    signature = digest.hexdigest()
    if not (dest.is_file() and stamp.is_file() and read_json(stamp).get("input") == signature
            and read_json(stamp).get("bytes") == dest.stat().st_size):
        temp = grid/"projection.pending.mp4"
        render(video, temp, view, ticks, transforms)
        temp.replace(dest)
        stamp.write_text(json.dumps(dict(input=signature, bytes=dest.stat().st_size)), encoding="utf-8")
    with av.open(str(dest)) as stream:
        for packet, t in zip(sorted(p.pts for p in stream.demux(video=0) if p.pts is not None),
                             ticks, strict=True):
            if abs(float(packet * stream.streams.video[0].time_base) - t) > 1/90000:
                raise ValueError("俯视视频与观测时间戳错位。")
    return dest


def read_states(grid, ticks, excluded):
    """Keep one timeline per cell. Store forecasts at the frame that issued them."""
    runs = []
    for t in TRACKERS:
        for m in MODELS:
            folder = grid/t/m
            run = [{} for _ in ticks]
            for row in rows(folder, "states.csv"):
                k = row["vehicle_id"]
                if k in excluded:
                    continue
                i = ticks[float(row["time_s"])]
                pos = [float(row["filtered_"+a+"_m"] or row[a+"_m"]) for a in "xy"]
                run[i][k] = dict(z=ZONES.index(row["zone"]), s=int(row["segment"]),
                                 p=pos, v=float(row["speed_kmh"]) if row["speed_kmh"] else None, f={})
            for row in rows(folder, "forecasts.csv"):
                k = row["vehicle_id"]
                if k in excluded:
                    continue
                state = run[ticks[float(row["time_s"])]][k]
                h = float(row["horizon_s"])
                if int(row["segment"]) != state["s"] or row["zone"] != ZONES[state["z"]]:
                    raise ValueError("预测与发出预测的轨迹段不一致。")
                state["f"][f"{h:g}"] = [float(row["pred_x_m"]), float(row["pred_y_m"])]
            runs.append(run)
    return runs


def match_sample(row, runs, ticks, reference):
    """Verify each displayed connector against the common box, never a filtered point."""
    i, j = (ticks[round(float(row[key]), 6)] for key in ("time_s", "target_s"))
    k, h, zone = row["vehicle_id"], float(row["horizon_s"]), row["zone"]
    z = ZONES.index(zone)
    target = reference[j, k, zone]
    errors = []
    for name, run in zip(CASES, runs, strict=True):
        start, end = run[i][k], run[j][k]
        distance = math.dist(start["f"][f"{h:g}"], target)
        if (start["z"] != z or end["z"] != z or start["s"] != end["s"] or
                start["v"] is None or not math.isclose(distance, float(row[name+"_m"]), abs_tol=1e-8)):
            raise ValueError(f"{name} 的 {k} 号车回放与共同参照不符。")
        errors.append(distance)
    return dict(i=i, j=j, k=k, h=h, z=z, ref=target, e=errors)


def load_data(folder, grid, source, view, ticks, transforms):
    meta = read_json(grid/"experiment.json")
    if (source["file"] != meta["file"] or len(ticks) != meta["frames"] or
            meta["cases"] != len(CASES) or not meta["cv_verified"]):
        raise ValueError("请使用同一段实拍生成的完整运动学对照结果。")
    for name in ("states.csv", "forecasts.csv"):
        if (folder/name).read_bytes() != (grid/"lk"/"cv"/name).read_bytes():
            raise ValueError("LK 基线与实验不匹配。")
    numbers = {t: i for i, t in enumerate(ticks)}
    by_time = {round(t, 6): i for t, i in numbers.items()}
    boxes = [{} for _ in ticks]
    reference = {}
    for r in rows(folder, "boxes.csv"):
        i, k = numbers[float(r["time_s"])], r["vehicle_id"]
        boxes[i][k] = dict(box=[round(float(r[a])) for a in ("left", "top", "right", "bottom")])
        if r["box_zone"]:
            reference[i, k, r["box_zone"]] = [float(r["box_"+a+"_m"]) for a in "xy"]
    _smooth_boxes(boxes, ticks)
    runs = read_states(grid, numbers, meta["excluded"])
    samples, paired = [], []
    for row in rows(grid, "paired.csv"):
        sample = match_sample(row, runs, by_time, reference)
        if abs(ticks[sample["j"]] - ticks[sample["i"]] - sample["h"]) > 1e-6:
            raise ValueError("预测时长与原片时间不符。")
        samples.append(sample)
        paired.append({key: value if key in ("zone", "vehicle_id") else float(value)
                       for key, value in row.items()})
    summary, _ = summarize_grid(paired, CASES)
    for check, stored in zip(summary, rows(grid, "summary.csv"), strict=True):
        for key, value in check.items():
            if isinstance(value, str):
                valid = value == stored[key]
            else:
                valid = math.isclose(value, float(stored[key]), abs_tol=1e-8)
            if not valid:
                raise ValueError(f"实验汇总与逐次预测记录不符，字段 {key}。")
    roads = [dict(poly=zone.tolist(), map=mapping.tolist()) for mapping, zone, _, _ in view.layers]
    cameras = [[np.linalg.inv(h).tolist() if h is not None else None for h in pair]
               for pair in transforms]
    return dict(ticks=ticks, tracks=runs, samples=samples, summary=summary,
                stability=list(rows(grid, "stability.csv")), meta=meta, roads=roads,
                camera=cameras, width=view.w, height=view.h, panel=view.panel,
                boxes=[{k: b["box"] for k, b in group.items()} for group in boxes])


def build(video, folder, grid):
    source = read_json(folder/"source.json")
    view, ticks, transforms = geometry(folder, source)
    data = load_data(folder, grid, source, view, ticks, transforms)
    movie = prepare_movie(video, folder, grid, source, view, ticks, transforms)
    script = (ASSETS/"showcase.js").read_text(encoding="utf-8")
    style = (ASSETS/"showcase.css").read_text(encoding="utf-8")
    template = (ASSETS/"showcase.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    output = grid/"showcase.html"
    page = (template.replace("{{style}}", style).replace("{{script}}", script)
            .replace("{{movie}}", base64.b64encode(movie.read_bytes()).decode("ascii"))
            .replace("{{data}}", payload.replace("<", "\\u003c")))
    output.write_text(page, encoding="utf-8")
    print(f"已生成 {output}，{len(ticks)} 帧，{len(data['samples'])} 个共同预测，"
          f"{len(data['samples'])*len(CASES)} 条误差连线已核对。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", type=Path, required=True, help="提取轨迹时使用的第三段原片")
    cli.add_argument("--lk", type=Path, required=True, help="LK 双路标定结果目录")
    cli.add_argument("--grid", type=Path, required=True, help="已有的 16 组运动学实验目录")
    args = cli.parse_args()
    build(args.video, args.lk, args.grid)
