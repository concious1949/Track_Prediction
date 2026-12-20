"""Compare point trackers on the same detections, roads and observation times."""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote


LABELS = {"lk": "LK 光流", "co": "CoTracker3 原版", "long": "CoTracker3 长时版", "tap": "TAPNext", "reset": "TAPNext 重选点"}
BACKENDS = {"lk": "lk", "co": "cotracker3", "long": "cotracker3-long", "tap": "tapnext", "reset": "tapnext"}


def rows(folder, filename):
    with (folder / filename).open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(row, field="time_s"):
    return row["vehicle_id"], row["zone"], round(float(row[field]), 6)


def paired_runs(paths):
    """Verify the common measurements before taking the intersection of predictions."""
    lk = paths["lk"]
    runs = {m: read_json(p / "tracking.json") for m, p in paths.items()}
    if "long" in paths and runs["co"].get("context") != runs["long"].get("context"):
        raise ValueError("两个 CoTracker3 实验的时间窗口长度不一致。")
    source = read_json(lk / "source.json")
    files = ["detections.csv", "alignment.csv", "association.csv"]
    if "main" in source:
        files.append("alignment_main.csv")
    for m, p in paths.items():
        run = runs[m]
        if run["tracker"] != BACKENDS[m] or bool(run.get("reseed")) != (m == "reset"):
            raise ValueError(f"{p} 与 {LABELS[m]} 的追踪设置不符。")
        if any(run[k] != runs["lk"][k] for k in ("frames", "model", "kalman")):
            raise ValueError("帧数或运动估计参数不一致。")
        if source != read_json(p / "source.json"):
            raise ValueError("原片或标定不一致。")
        for name in files:
            if p != lk and (lk/name).read_bytes() != (p/name).read_bytes():
                raise ValueError(f"{p} 的 {name} 不一致。")
    reference = {}
    fields = "time_s vehicle_id category left top right bottom box_zone box_x_m box_y_m".split()
    for group in zip(*(rows(p, "boxes.csv") for p in paths.values()), strict=True):
        x = group[0]
        if any(x[k] != y[k] for y in group[1:] for k in fields):
            raise ValueError("车框、编号或落地点参照不一致。")
        if x["box_zone"]:
            k = x["vehicle_id"], x["box_zone"], round(float(x["time_s"]), 6)
            reference[k] = float(x["box_x_m"]), float(x["box_y_m"])
    return runs, reference


def paired_errors(lk, co, ref, excluded, **extra):
    """Use actual observations in each method's own uninterrupted segment."""
    return common_errors(dict(lk=lk, co=co, **extra), ref, excluded)


def common_errors(paths, ref, excluded):
    """Pair any number of runs by ID, road, issue time, horizon and observed target."""
    forecasts, segments = {}, {}
    for m, folder in paths.items():
        forecasts[m] = {(*key(r), float(r["horizon_s"])): r for r in rows(folder, "forecasts.csv")
                        if r["error_m"] and r["vehicle_id"] not in excluded}
        segments[m] = {key(r): r["segment"] for r in rows(folder, "states.csv")}
    common = set.intersection(*(set(d) for d in forecasts.values()))
    result = []
    for k in sorted(common, key=lambda k: (k[-1], k[2], k[0])):
        group = {m: d[k] for m, d in forecasts.items()}
        target = key(next(iter(group.values())), "target_s")
        if target not in ref or any(key(r, "target_s") != target or
                                    segments[m].get(target) != r["segment"]
                                    for m, r in group.items()):
            continue
        entry = dict(vehicle_id=k[0], zone=k[1], time_s=k[2], horizon_s=k[3], target_s=target[2])
        for m, r in group.items():
            entry[m+"_m"] = math.dist((float(r["pred_x_m"]), float(r["pred_y_m"])), ref[target])
            entry[m+"_self_m"] = float(r["error_m"])
        result.append(entry)
    return result


def speed_samples(paths, excluded):
    speeds = {m: {key(r): (r["segment"], float(r["speed_kmh"])) for r in rows(p, "states.csv")
                  if r["speed_kmh"] and r["vehicle_id"] not in excluded}
              for m, p in paths.items()}
    common = set.intersection(*(set(d) for d in speeds.values()))
    paired = defaultdict(list)
    for k in sorted(common, key=lambda k: k[2]):
        paired[k[:2]].append((k[2], {m: d[k] for m, d in speeds.items()}))
    return paired


def summarize(errors, methods=("lk", "co")):
    stats = []
    by_horizon = defaultdict(list)
    for row in errors:
        by_horizon[row["horizon_s"]].append(row)
    for h, samples in sorted(by_horizon.items()):
        for zone in ["all", *sorted({s["zone"] for s in samples})]:
            subset = [s for s in samples if zone == "all" or s["zone"] == zone]
            ids = {s["vehicle_id"] for s in subset}
            row = dict(horizon_s=h, zone=zone, pairs=len(subset), ids=len(ids))
            for method in methods:
                values = [s[method+"_m"] for s in subset]
                row[method+"_m"] = mean(values)
                row[method+"_median_m"] = median(values)
                row[method+"_per_id_m"] = mean(mean(s[method+"_m"] for s in subset
                                                    if s["vehicle_id"] == i) for i in ids)
                row[method+"_self_m"] = mean(s[method+"_self_m"] for s in subset)
            # A win counts once per ID, regardless of how long it remained in view.
            wins = Counter()
            for vehicle in ids:
                car = [s for s in subset if s["vehicle_id"] == vehicle]
                scores = {m: mean(s[m+"_m"] for s in car) for m in methods}
                best = min(scores.values())
                winners = [m for m, v in scores.items() if math.isclose(v, best, abs_tol=1e-9)]
                wins[winners[0] if len(winners) == 1 else "ties"] += 1
            row.update({m+"_wins": wins[m] for m in methods})
            row["ties"] = wins["ties"]
            stats.append(row)
    return stats


def co_deltas(errors):
    """Compare the two CoTracker3 variants on each ID's identical forecast origins."""
    groups = defaultdict(list)
    for e in errors:
        groups[e["horizon_s"], e["vehicle_id"], e["zone"]].append(e)
    result = []
    for (h, k, zone), group in groups.items():
        old = mean(e["co_m"] for e in group)
        new = mean(e["long_m"] for e in group)
        result.append(dict(horizon_s=h, vehicle_id=k, zone=zone, samples=len(group),
                           first_s=min(e["time_s"] for e in group),
                           last_s=max(e["time_s"] for e in group),
                           old_m=old, long_m=new, change_m=new-old))
    return sorted(result, key=lambda r: (r["horizon_s"], r["change_m"]))


def change_panel(changes, names):
    if not changes:
        return ""
    chunks = ['<h2>保留车身点之后，哪些车变化最大？</h2>',
              '<p>每行用长时版减去原版的平均偏差。负值向左，表示更接近参照。'
              '时间列为发出预测的原片时刻。<a href="co_changes.csv">下载逐车对照表</a></p>']
    for h in sorted({r["horizon_s"] for r in changes}):
        group = [r for r in changes if r["horizon_s"] == h]
        scale = max(abs(r["change_m"]) for r in group) or 1
        improved = sum(r["change_m"] < 0 for r in group)
        chunks.append(f'<details class="deltas" {"open" if h == changes[0]["horizon_s"] else ""}>'
                      f'<summary>预测 {h:g} 秒　·　{improved} / {len(group)} 组轨迹的偏差减小</summary>'
                      '<section><table><thead><tr><th>编号</th><th>路段</th><th>原片时间（秒）</th>'
                      '<th>样本</th><th>原版（米）</th><th>长时版（米）</th>'
                      '<th style="text-align:center">减小　←　0　→　增大</th><th>变化（米）</th>'
                      '</tr></thead><tbody>')
        for r in group:
            delta = r["change_m"]
            side, color = ("right", "#007461") if delta < 0 else ("left", "#b55221")
            chunks.append(f'<tr><td>#{escape(r["vehicle_id"])}</td><td>{names[r["zone"]]}</td>'
                          f'<td>{r["first_s"]:.2f} – {r["last_s"]:.2f}</td><td>{r["samples"]}</td>'
                          f'<td>{r["old_m"]:.3f}</td><td>{r["long_m"]:.3f}</td>'
                          f'<td><div class="bar"><i style="{side}:50%;width:{49*abs(delta)/scale:.2f}%;'
                          f'background:{color}"></i></div></td>'
                          f'<td style="color:{color}">{delta:+.3f}</td></tr>')
        chunks.append("</tbody></table></section></details>")
    return "".join(chunks)


def diagnostics(paths, runs, excluded):
    result = []
    for m, folder in paths.items():
        run = runs[m]
        statuses = Counter(r["point_status"] for r in rows(folder, "boxes.csv")
                           if r["vehicle_id"] not in excluded and r["point_status"] not in ("outside", "start"))
        speeds = [r for r in rows(folder, "states.csv") if r["speed_kmh"] and r["vehicle_id"] not in excluded]
        result.append(dict(method=m, seconds=run["measure_s"], peak_mib=run.get("peak_allocated_mib"),
                           ids=len({r["vehicle_id"] for r in speeds}), speeds=len(speeds),
                           tracked=statuses["tracked"], fallback=sum(statuses.values())-statuses["tracked"],
                           drift=statuses["drift"], few_visible=statuses["few_visible"],
                           few_corners=statuses["few_corners"], weak_consensus=statuses["weak_consensus"]))
    return result


def write_csv(path, data):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def segment_plot(points, methods):
    t0, t1 = points[0][0], points[-1][0]
    values = [v for _, group in points for _, v in group.values()]
    bottom, top = min(values)-.5, max(values)+.5
    curves = []
    for m in methods:
        path, last = [], None
        for t, group in points:
            segment, speed = group[m]
            x = 4 + 212*(t-t0)/max(t1-t0, .001)
            y = 38 - 36*(speed-bottom)/(top-bottom)
            split = not last or t-last[0] > .1 or last[1] != segment
            path.append(f'{"M" if split else "L"}{x:.1f} {y:.1f}')
            last = (t, segment)
        curves.append(f'<path class="{m}" d="{" ".join(path)}"/>')
    return '<svg width="220" height="40" viewBox="0 0 220 40">'+"".join(curves)+"</svg>"


def write_page(out, paths, runs, errors, stats, speeds, excluded, metrics, changes):
    names = {"main": "右侧主路", "calibrated": "左侧道路", "extended": "外推区", "all": "合计"}
    links, timings, total, cars = [], [], [], []
    for row in metrics:
        m = row["method"]
        try:
            url = quote(Path(os.path.relpath(paths[m]/"index.html", out)).as_posix(), safe="/:")
        except ValueError:
            url = (paths[m]/"index.html").resolve().as_uri()
        links.append(f'<a href="{url}">{LABELS[m]} 回放 ↗</a>')
        memory = f'{row["peak_mib"]:.0f}' if row["peak_mib"] is not None else "—"
        timings.append(f'<tr><td class="{m}">{LABELS[m]}</td><td>{row["seconds"]:.1f}</td>'
                       f'<td>{memory}</td><td>{row["ids"]}</td><td>{row["speeds"]}</td>'
                       f'<td>{row["tracked"]}</td><td>{row["fallback"]}</td></tr>')
    for row in stats:
        zone = row["zone"]
        cells = ""
        for m in paths:
            values = [("sample", "_m"), ("equal", "_per_id_m"), ("median", "_median_m")]
            numbers = "".join(f'<span class="{tag}">{row[m+suffix]:.3f}</span>'
                              for tag, suffix in values)
            cells += f'<td class="{m}">{numbers}</td>'
            # The radio control switches the visible statistic without loading any script.
        total.append(f'<tr class="{zone}"><td>{row["horizon_s"]:g} s</td><td>{names[zone]}</td>'
                     f'<td>{row["ids"]}</td><td>{row["pairs"]}</td>{cells}</tr>')
    horizon = stats[0]["horizon_s"]
    wins = "，".join(f'{LABELS[m]} {stats[0][m+"_wins"]} 个' for m in paths)
    if stats[0]["ties"]:
        wins += f'，并列 {stats[0]["ties"]} 个'
    delta = []
    for m in paths:
        if m == "lk":
            continue
        diffs = [abs(group["lk"][1]-group[m][1]) for pts in speeds.values() for _, group in pts]
        if diffs:
            delta.append(f"{LABELS[m]} 与 LK 平均相差 {mean(diffs):.2f} km/h")
    speed_note = "，".join(delta) + "。" if delta else ""
    for (k, zone), pts in sorted(speeds.items(), key=lambda item: item[1][0][0]):
        group = [r for r in errors if r["horizon_s"] == horizon and
                 r["vehicle_id"] == k and r["zone"] == zone]
        cells = []
        for m in paths:
            v = mean(series[m][1] for _, series in pts)
            err = mean(r[m+"_m"] for r in group) if group else None
            e = f"{err:.3f}" if err is not None else "—"
            cells.append(f'<td class="{m}">{v:.1f} / {e}</td>')
        cars.append(f'<tr><td>#{escape(k)}</td><td>{names[zone]}</td>'
                    f'<td>{pts[0][0]:.2f} – {pts[-1][0]:.2f}</td><td>{segment_plot(pts, paths)}</td>'
                    f'<td>{len(group)}</td>{"".join(cells)}</tr>')
    note = "统计已排除编号 " + "、".join(map(escape, sorted(excluded))) + "。" if excluded else ""
    count = sum(map(len, speeds.values()))
    headers = "".join(f'<th class="{m}">{LABELS[m]}</th>' for m in paths)
    labels = "　·　".join(f'<span class="{m}">{LABELS[m]}</span>' for m in paths)
    self_errors = "，".join(f'{LABELS[m]} {stats[0][m+"_self_m"]:.3f} 米' for m in paths)
    mode = "LK 与 CoTracker3 原版每帧重选点。"
    if "long" in paths:
        mode += "CoTracker3 长时版在重叠窗口中延续同一组车身点。"
    if "tap" in paths:
        mode += "TAPNext 为每辆车保留点和历史状态。"
    if "reset" in paths:
        mode += "重选点组每帧重新初始化 TAPNext，沿用相同的角点选取规则。"
    page = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>车辆点追踪对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#192e3d;font:15px/1.65 system-ui,"Microsoft Yahei",sans-serif}
main{max-width:1260px;margin:auto;padding:30px 4%}header{border-top:4px solid #193846;padding-top:24px}
small{color:#546b7b;letter-spacing:.08em}h1{font-size:clamp(22px,3vw,32px);margin:10px 0}h2{margin-top:32px;font-size:20px}
p{color:#4d6474}nav{display:flex;flex-wrap:wrap;gap:12px}nav a{background:#1e414d;color:white;padding:8px 14px;border-radius:5px}
a{color:#14619a;text-decoration:none}nav a:hover{background:#096e72}section{overflow-x:auto;border:1px solid #dce4e6;border-radius:8px}
table{width:100%;background:white;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{border-bottom:1px solid #e7ecee;padding:9px 12px}th{color:#475d69;font-size:13px;background:#eaf0f1}
td:first-child,th:first-child{text-align:left}.all{font-weight:650;background:#f5f9fa}tr:hover{background:#f4fafb}
.lk{color:#14619a}.co{color:#a84d0b}.tap{color:#007461}.reset{color:#7550ac}.long{color:#6935ab}
.deltas summary{padding:6px 0;font-weight:600}
.bar{height:14px;position:relative;min-width:168px;background:linear-gradient(90deg,transparent 49.7%,#99aab7 49.7% 50.3%,transparent 50.3%)}
.bar i{position:absolute;top:2px;height:10px;border-radius:2px}
svg{display:block;margin-left:auto}path{stroke:currentColor;fill:none;stroke-width:1.8;stroke-linejoin:round}
.data{padding:14px 0 0} .data label{cursor:pointer;margin-right:12px;padding:5px 9px;border-radius:4px;display:inline-block}
.data input{accent-color:#0b675e}.data input:checked+label{background:#dff2ed;color:#03554d;font-weight:600}
.data table{margin-top:10px}.data td span,.data p{display:none}
#sample:checked~table .sample,#equal:checked~table .equal,#median:checked~table .median{display:inline}
#sample:checked~p.sample,#equal:checked~p.equal,#median:checked~p.median{display:block;margin:10px 14px}
#sample{margin-left:14px}
summary{cursor:pointer}details{margin:12px 0}footer{padding:22px 0}
</style><main><header>"""
    page += f"""<small>车身点追踪对照　 /　{runs["lk"]["frames"]:,} 帧　 /　{len(speeds)} 组可比轨迹</small>
<h1>{labels}</h1>
<p>各组使用相同的 YOLOX 检测框、编号、稳像、标定及运动估计设置。{mode}{note}</p>
<nav>{"".join(links)}</nav></header>
<h2>预测位置离后来的检测框有多远</h2>
<p>距离单位为米，越小越接近目标帧的原始检测框底边中心投影。
按车、路段、起点和预测时长配对。每组都要在同一连续轨迹中观测到目标帧。</p>
<section class="data">
<input id="sample" type="radio" name="view" checked><label for="sample">按样本平均</label>
<input id="equal" type="radio" name="view"><label for="equal">按编号平均</label>
<input id="median" type="radio" name="view"><label for="median">样本中位数</label>
<p class="sample">每个预测起点权重相同。在测速区停留较久的车会贡献更多样本。</p>
<p class="equal">先分别算出每个编号的平均偏差，再取平均。每个编号权重相同。</p>
<p class="median">取所有共同样本的中位数，减少少数大偏差对结果的影响。</p>
<table><thead><tr><th>预测时长</th><th>路段</th><th>编号数</th><th>共同样本</th>
{headers}</tr></thead><tbody>{"".join(total)}</tbody></table></section>
<p>按编号比较 {horizon:g} 秒预测的平均偏差，偏差最小的编号数为 {wins}。
这个计数不区分每次领先的幅度。</p>
<p>各组都用检测框修正落地点。框底会抖动，路面尺度也未实测，以上数字无法验证绝对车速。相邻样本可能来自同一辆车。</p>
<details><summary>为什么回放中的偏差不同？</summary>
<p>回放把预测与各自的后续观测对照，也允许在连续轨迹内插值。上表改用共同参照，去掉了需要插值的目标帧。
对同一批 {horizon:g} 秒样本，若以各自的后续观测为参照，平均偏差为 {self_errors}。</p></details>
{change_panel(changes, names)}
<h2>处理耗时与追踪情况</h2>
<section><table><thead><tr><th>方法</th><th>用时（秒）</th><th>显存（MiB）</th><th>测速编号</th><th>速度读数</th>
<th>点追踪修正</th><th>退回框底</th></tr></thead><tbody>{"".join(timings)}</tbody></table></section>
<p>用时包括解码、点追踪和运动估计，不含检测、稳像、关联、模型加载及渲染。显存为 PyTorch 峰值已分配量。
修正和退回次数按车辆逐帧统计，跳过起步及不可测区域，统计在最终落地点检查前进行。</p>
<h2>逐车查看速度与 {horizon:g} 秒预测</h2>
<p>共 {count} 组同时刻速度。{speed_note}末尾各列依次给出平均车速（km/h）和平均预测偏差（米）。横杠表示没有共同预测。
曲线颜色对应列名，每行按该车速度范围缩放。</p>
<section><table><thead><tr><th>编号</th><th>路段</th><th>原片时间（秒）</th><th>速度变化</th>
<th>样本</th>{headers}</tr></thead><tbody>{"".join(cars)}</tbody></table></section>
<footer><a href="paired.csv">逐条预测</a>　<a href="summary.csv">汇总表</a>　<a href="metrics.csv">追踪统计</a></footer>
</main></html>"""
    (out/"index.html").write_text(page, encoding="utf-8")


def compare(lk, co, out, excluded, *, tap=None, reset=None, co_long=None):
    extra = {k: v for k, v in (("long", co_long), ("tap", tap), ("reset", reset)) if v is not None}
    paths = dict(lk=lk, co=co, **extra)
    if out.resolve() in (p.resolve() for p in paths.values()):
        raise ValueError("请选择单独的对照输出目录，以免覆盖回放。")
    runs, ref = paired_runs(paths)
    errors = paired_errors(lk, co, ref, excluded, **extra)
    if not errors:
        raise ValueError("没有匹配到同车、同路段、同一时刻的有效预测。")
    speeds = speed_samples(paths, excluded)
    stats = summarize(errors, paths)
    metrics = diagnostics(paths, runs, excluded)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"paired.csv", errors)
    write_csv(out/"summary.csv", stats)
    write_csv(out/"metrics.csv", metrics)
    changes = co_deltas(errors) if "long" in paths else []
    if changes:
        write_csv(out/"co_changes.csv", changes)
    write_page(out, paths, runs, errors, stats, speeds, excluded, metrics, changes)
    for s in stats:
        values = "，".join(f'{LABELS[m]} {s[m+"_m"]:.3f} m' for m in paths)
        print(f'{s["horizon_s"]:g}s {s["zone"]} · {s["ids"]} 个编号，{s["pairs"]} 组 · {values}')
    print("对照报告", out/"index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lk", type=Path, required=True)
    parser.add_argument("--co", type=Path, required=True)
    parser.add_argument("--co-long", type=Path, help="CoTracker3 长时版输出")
    parser.add_argument("--tap", type=Path, help="TAPNext 持续追踪输出")
    parser.add_argument("--tap-reseed", type=Path, help="TAPNext 重选点实验输出")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-id", nargs="*", default=[])
    args = parser.parse_args()
    compare(args.lk, args.co, args.out, set(args.exclude_id), tap=args.tap, reset=args.tap_reseed,
            co_long=args.co_long)
