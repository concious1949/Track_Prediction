"""Compare one dual-road run with the previous extrapolated run on the same detector output."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def paired(before, after):
    if (before/"detections.csv").read_bytes() != (after/"detections.csv").read_bytes():
        raise ValueError("检测输入有差异，请先核对轨迹对应关系。")
    aliases = {r["after_id"]: r["final_id"] for r in read(after/"association.csv")
               if r["action"] == "join"}

    def errors(folder, zone):
        positions = {(r["vehicle_id"], r["time_s"]) for r in read(folder/"boxes.csv")
                     if r["zone"] == zone}
        records = {}
        for r in read(folder/"forecasts.csv"):
            k, t = r["vehicle_id"], r["time_s"]
            if (k, t) not in positions or not r["error_m"] or float(r["horizon_s"]) != .5:
                continue
            key = (aliases.get(k, k) if folder == before else k, float(t))
            if key in records:
                raise ValueError("配对时出现重复车辆和时刻。")
            records[key] = float(r["error_m"])
        return records

    old, new = errors(before, "extended"), errors(after, "main")
    common = sorted(old.keys() & new.keys(), key=lambda k: k[1])
    if not common:
        raise ValueError("两次结果没有共同的半秒预测样本。")
    with (after/"paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vehicle_id", "time_s", "old_error_m", "new_error_m"])
        for k in common:
            writer.writerow([*k, old[k], new[k]])
    print("右侧两版各自有效样本数", len(old), len(new))
    print("共同样本", len(common), "涉及编号", len({k for k, _ in common}))
    for records in [old, new]:
        values = [records[k] for k in common]
        print("半秒位置偏差，均值和中位数（米）", np.mean(values), np.median(values))


def jitter(folder):
    from track_prediction.traffic_view import _smooth_boxes

    ticks = [float(r["time_s"]) for r in read(folder/"alignment.csv")]
    by_time = defaultdict(dict)
    for r in read(folder/"boxes.csv"):
        rect = [round(float(r[c])) for c in ("left", "top", "right", "bottom")]
        by_time[float(r["time_s"])][r["vehicle_id"]] = dict(box=rect)
    rows = [by_time[t] for t in ticks]

    def residuals():
        values = []
        for i in range(1, len(rows)-1):
            a, b, c = rows[i-1:i+2]
            weight = (ticks[i]-ticks[i-1]) / (ticks[i+1]-ticks[i-1])
            for k in a.keys() & b.keys() & c.keys():
                expected = (1-weight)*np.array(a[k]["box"]) + weight*np.array(c[k]["box"])
                values.append(np.linalg.norm(b[k]["box"]-expected))
        return values

    before = residuals()
    _smooth_boxes(rows, ticks)
    after = residuals()
    print("连续三帧样本数", len(before))
    print("显示框四坐标残差的均值（像素）", np.mean(before), np.mean(after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    paired(args.before, args.after)
    jitter(args.after)
