"""Recompute a 4 x 4 motion experiment from saved, registered dual-road tracks."""

import argparse
import io
import json
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, median

import numpy as np

from examples.compare_trackers import (
    LABELS, common_errors, paired_runs, read_json, rows, speed_samples, write_csv,
)
from track_prediction.geometry import Scene
from track_prediction.multi import RoadMotions
from track_prediction.reports import read_tracks, write_reports

TRACKERS = ("lk", "co", "long", "tap")
MODELS = {
    "cv": ("cv", False, "匀速"),
    "cv_kf": ("cv", True, "匀速 + 卡尔曼"),
    "ca": ("ca", False, "匀加速"),
    "ca_kf": ("ca", True, "匀加速 + 卡尔曼"),
}
HORIZONS = (.5, 1., 2.)


def calibration(source):
    main = source["main"]
    return {
        "calibrated": Scene(source["resolution"], source["pixels"], source["metres"], source["reference"]),
        "main": Scene(main["image_size"], main["image_points"], main["ground_m"], main["reference_s"]),
    }


def load_points(folder, ticks):
    """Read accepted contacts in original box order. Registration has already been applied."""
    streams = {"calibrated": read_tracks(folder/"tracks_aligned.csv"),
               "main": read_tracks(folder/"tracks_main_aligned.csv")}
    points = []
    last = {}
    for row in rows(folder, "boxes.csv"):
        zone = row["zone"]
        if not zone:
            continue
        if zone not in streams:
            raise ValueError("本实验仅比较独立标定的两条道路。")
        t, k = float(row["time_s"]), row["vehicle_id"]
        obs = next(streams[zone], None)
        if obs is None or (obs.time_s, obs.vehicle_id) != (t, k):
            raise ValueError(f"{folder} 对齐轨迹与 {zone} 的车框记录不匹配，编号 {k}，{t} 秒。")
        if t not in ticks or t <= last.get(k, -1):
            raise ValueError(f"{folder} 时间戳重复、逆序或不在原片中。")
        points.append((zone, obs))
        last[k] = t
    if any(next(s, None) is not None for s in streams.values()):
        raise ValueError(f"{folder} 对齐轨迹含有未匹配的观测。")
    return points


def replay(points, scenes, model, kalman):
    engine = RoadMotions(model, kalman)
    return [engine.update(obs.vehicle_id, zone, scenes[zone], obs) for zone, obs in points]


def run_cases(paths, out, scenes, ticks):
    cases = {}
    for tracker, folder in paths.items():
        points = load_points(folder, ticks)
        for motion, (model, kalman, _) in MODELS.items():
            target = out/tracker/motion
            cases[f"{tracker}_{motion}"] = target
            states = replay(points, scenes, model, kalman)
            # write_reports prints self-referenced metrics. Print only paired scores here.
            with redirect_stdout(io.StringIO()):
                write_reports(target, states, HORIZONS, None)
            if motion == "cv":
                for name in ("states.csv", "forecasts.csv"):
                    if (target/name).read_bytes() != (folder/name).read_bytes():
                        raise ValueError(f"{tracker} 复算的 {name} 与原匀速基线不一致。")
        print(f"{LABELS[tracker]} · {len(points)} 条落地点，4 组已完成，原匀速结果逐字节一致。")
    return cases


def summarize_grid(errors, cases):
    """Score all cells over identical samples, including equal-ID means and stratified results."""
    groups = defaultdict(list)
    for e in errors:
        for zone in ("all", e["zone"]):
            groups[e["horizon_s"], zone].append(e)
    summary, by_car = [], []
    for (h, zone), group in sorted(groups.items()):
        for case in cases:
            tracker, model = case.split("_", 1)
            ids = defaultdict(list)
            for r in group:
                ids[r["vehicle_id"]].append(r[case+"_m"])
            values = [r[case+"_m"] for r in group]
            base = dict(horizon_s=h, zone=zone, tracker=tracker, model=model)
            summary.append(dict(**base, n=len(values), ids=len(ids), mean_m=mean(values),
                                median_m=median(values), p90_m=float(np.percentile(values, 90)),
                                per_id_m=mean(mean(v) for v in ids.values()),
                                self_m=mean(r[case+"_self_m"] for r in group)))
            if zone != "all":
                for k, vals in ids.items():
                    by_car.append(dict(**base, vehicle_id=k, n=len(vals), mean_m=mean(vals),
                                       median_m=median(vals)))
    return summary, by_car


def speed_table(speeds, ticks, cases):
    """Respect source frame adjacency and never difference across a segment boundary."""
    frame_number = {round(t, 6): i for i, t in enumerate(ticks)}
    table = []
    jumps = {k: [] for k in cases}
    for (k, zone), samples in speeds.items():
        prev = None
        for t, group in samples:
            idx = frame_number[t]
            contiguous = (prev is not None and prev[0]+1 == idx and
                          all(group[m][0] == prev[1][m][0] for m in cases))
            if contiguous:
                for m in cases:
                    jumps[m].append(abs(group[m][1] - prev[1][m][1]))
            table.append(dict(vehicle_id=k, zone=zone, time_s=t, continuous=int(contiguous),
                              **{m: group[m][1] for m in cases}))
            prev = idx, group
    stats = [dict(case=m, speeds=len(table), adjacent=len(changes),
                  mean_step_kmh=mean(changes) if changes else None,
                  median_step_kmh=median(changes) if changes else None)
             for m, changes in jumps.items()]
    return table, stats


def factor_ranges(summary):
    """Descriptive sensitivity of mean endpoint distance, not causal attribution."""
    blocks = defaultdict(dict)
    for r in summary:
        blocks[r["horizon_s"], r["zone"]][r["tracker"], r["model"]] = r["mean_m"]
    result = []
    for (h, zone), grid in blocks.items():
        for models in (list(MODELS), ["cv", "cv_kf"]):
            across_motion = [np.ptp([grid[t, m] for m in models]) for t in TRACKERS]
            across_tracker = [np.ptp([grid[t, m] for t in TRACKERS]) for m in models]
            result.append(dict(horizon_s=h, zone=zone, models="all" if len(models)==4 else "cv_only",
                               motion_range_m=float(mean(across_motion)),
                               tracker_range_m=float(mean(across_tracker))))
    return result


def write_dashboard(out, data):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = template.replace("{{data}}", payload.replace("<", "\\u003c"))
    (out/"index.html").write_text(page, encoding="utf-8")


def experiment(paths, out, excluded):
    if any(p.resolve() == out.resolve() or p.resolve().is_relative_to(out.resolve()) for p in paths.values()):
        raise ValueError("请为实验另选输出目录，避免覆盖基线。")
    runs, ref = paired_runs(paths)
    source = read_json(paths["lk"]/"source.json")
    if "main" not in source or runs["lk"]["model"] != "cv" or runs["lk"]["kalman"]:
        raise ValueError("本实验需要两路独立标定、未滤波的匀速基线。")
    ticks = [float(r["time_s"]) for r in rows(paths["lk"], "alignment.csv")]
    if len(ticks) != runs["lk"]["frames"] or ticks != sorted(set(ticks)):
        raise ValueError("原片帧数或时间戳与运行记录不符。")
    cases = run_cases(paths, out, calibration(source), set(ticks))
    errors = common_errors(cases, ref, excluded)
    if not errors:
        raise ValueError("16 组没有完全匹配的预测起点与终点。")
    summary, cars = summarize_grid(errors, cases)
    speeds, stability = speed_table(speed_samples(cases, excluded), ticks, cases)
    effects = factor_ranges(summary)
    for name, data in (("summary", summary), ("paired", errors), ("by_vehicle", cars),
                       ("speeds", speeds), ("stability", stability), ("ranges", effects)):
        write_csv(out/(name+".csv"), data)
    meta = dict(file=source["file"], frames=len(ticks), last_s=ticks[-1], excluded=sorted(excluded),
                trackers={t: LABELS[t] for t in TRACKERS}, models={m: v[2] for m, v in MODELS.items()},
                cv_verified=True, cases=len(cases))
    (out/"experiment.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for h in HORIZONS:
        block = [r for r in summary if r["horizon_s"] == h and r["zone"] == "all"]
        if not block:
            print(f"{h:g} 秒没有共同样本。")
            continue
        print(f"{h:g} 秒 · {block[0]['ids']} 个编号 · {block[0]['n']} 组样本")
        for t in TRACKERS:
            print(f"{LABELS[t]:16}", "  ".join(f"{r['mean_m']:.4f}" for r in block if r["tracker"] == t))
    return dict(**meta, summary=summary, stability=stability, speeds=speeds, ranges=effects, cars=cars, errors=errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in TRACKERS:
        cli.add_argument("--co-long" if name == "long" else "--"+name, dest=name, type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--exclude-id", nargs="*", default=[])
    args = cli.parse_args()
    data = experiment({t: getattr(args, t) for t in TRACKERS}, args.out, set(args.exclude_id))
    write_dashboard(args.out, data)
