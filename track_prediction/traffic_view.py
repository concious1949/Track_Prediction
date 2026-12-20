"""Render the full timeline once. The offline player reuses the H.264 stream."""

import base64
import csv
from collections import defaultdict, deque
import json

import cv2
import numpy as np

from .geometry import project
from .preview import PreviewWriter
from .replay import _attach_errors, _rows, player_template
from .video import frames

INK = (46, 34, 17)
WHITE = (247, 248, 243)
TEAL = (179, 240, 68)
AMBER = (76, 186, 255)
BLUE = (250, 196, 133)


def _label(img, message, x, y, color, size=.52, thick=1):
    cv2.putText(img, message, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thick, cv2.LINE_AA)


def _poly(img, pts, color, width=1, closed=False):
    cv2.polylines(img, [np.rint(pts).astype(np.int32)], closed, color, width, cv2.LINE_AA)


def _labels(image, tags):
    """Place speed tags first, moving a conflicting label beside its own box."""
    height, width = image.shape[:2]
    used = []
    layout = []
    for valid, rect, tag, color in sorted(tags, key=lambda item: not item[0]):
        x, y, r, b = rect
        w = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, .53, 1)[0][0]+12
        places = [(x, y), (r-w, y), (r+3, y+23), (x-w-3, y+23),
                  (x, b+23), (r-w, b+23), (x, y-26), (r-w, y-26)]
        for u, v in places:
            if not (0 <= u <= width-w and 23 <= v <= height):
                continue
            if all(u+w+2 < a or u > c+2 or v+2 < d-23 or v-23 > d+2 for a, c, d in used):
                break
        else:
            u, v = max(0, min(x, width-w)), min(height, max(23, y))
        used.append((u, u+w, v))
        layout.append((u, v, w, tag, color))
    for u, v, w, tag, color in reversed(layout):
        cv2.rectangle(image, (u, v-23), (u+w, v), INK, -1)
        _label(image, tag, u+5, v-6, color, .53)


def _smooth_boxes(rows, ticks):
    """Symmetric display-only smoothing, never used for motion or scoring."""
    for i in range(2, len(rows)-2):
        if ticks[i+2] - ticks[i-2] > .24:
            continue
        for k, b in rows[i].items():
            window = [row.get(k) for row in rows[i-2:i+3]]
            if any(item is None for item in window):
                continue
            rects = np.array([item["box"] for item in window], dtype=float)
            size = rects[:, 2:]-rects[:, :2]
            if np.any(size.max(0) > 1.5*size.min(0)):
                continue
            # Local linear regression leaves constant image velocity unchanged.
            dt = np.array(ticks[i-2:i+3]) - ticks[i]
            weight = np.array([1., 2., 3., 2., 1.])
            weights = weight * (1 - dt * ((weight @ dt)/(weight @ dt**2)))
            box = weights @ rects / weights.sum()
            b["display"] = np.rint(box).astype(int).tolist()
    for row in rows:
        for b in row.values():
            if "display" in b:
                b["box"] = b.pop("display")


def _load(folder, matrices, horizons, has_states):
    ticks = list(matrices)
    lookup = {t: i for i, t in enumerate(ticks)}
    rows = [dict() for _ in ticks]
    histories = defaultdict(list)
    if has_states:
        for row in _rows(folder / "states.csv"):
            t = float(row["time_s"])
            obs = dict(t=t, i=lookup[t], xy=[float(row["x_m"]), float(row["y_m"])],
                       speed=float(row["speed_kmh"]) if row["speed_kmh"] else None,
                       segment=int(row["segment"]), errors={})
            histories[row["vehicle_id"]].append(obs)
        predictions = defaultdict(list)
        for row in _rows(folder / "forecasts.csv"):
            predictions[row["vehicle_id"]].append(row)
        for k, history in histories.items():
            _attach_errors(history, predictions[k], k)
            for obs in history:
                for e in obs["errors"].values():
                    e["start"] = history[e["start"]]["i"]
                rows[obs["i"]][k] = obs
            for row in predictions[k]:
                if float(row["horizon_s"]) == horizons[0]:
                    rows[lookup[float(row["time_s"])]][k]["future"] = [
                        float(row["pred_x_m"]), float(row["pred_y_m"])]
    for row in _rows(folder / "boxes.csv"):
        i, k = lookup[float(row["time_s"])], row["vehicle_id"]
        box = [int(round(float(row[n]))) for n in ("left", "top", "right", "bottom")]
        rows[i].setdefault(k, {}).update(box=box, zone=row["zone"])
    _smooth_boxes(rows, ticks)
    return ticks, rows


class TrafficView:
    def __init__(self, road, horizon):
        self.road = road
        self.horizon = horizon
        self.trails = defaultdict(deque)
        self.w, self.h = road.scene.image_size
        self.panel = round(self.h * .8)
        zones = [(project(road.h, road.scene.hull), TEAL)]
        if road.main is not None:
            zones.append((project(road.main.h, road.main.hull), AMBER))
        elif road.extra is not None:
            zones.append((road.extra, AMBER))
        pts = np.vstack([p for p, _ in zones])
        lo, hi = pts.min(0), pts.max(0)
        x, y = (hi+lo)/2
        self.dual = road.main is not None
        if self.dual:
            # Equal scale, separate local origins. The gap between panels is not a road distance.
            span = np.max([np.ptp(p, axis=0) for p, _ in zones], axis=0)
            s = min((self.panel/2-45)/span[0], (self.h-150)/span[1])
        else:
            s = min((self.panel-46)/(hi[0]-lo[0]), (self.h-150)/(hi[1]-lo[1]))
        self.layers = []
        self.ground = np.zeros((self.h, self.panel, 3), np.uint8)
        self.ground[:] = INK
        for j, (zone, color) in enumerate(zones):
            if self.dual:
                x, y = (zone.min(0)+zone.max(0))/2
            center = self.panel*((j+.5)/2 if self.dual else .5)
            canvas = np.array([[s, 0, center-s*x], [0, -s, self.h/2+s*y], [0, 0, 1]])
            mask = np.zeros(self.ground.shape[:2], np.uint8)
            outline = project(canvas, zone)
            cv2.fillConvexPoly(mask, np.rint(outline).astype(np.int32), 255)
            self.layers.append((canvas, zone, mask, color))
        self.canvas = self.layers[0][0]
        self.main_canvas = self.layers[1][0] if self.dual else None
        for axis in (0, 1):
            for v in np.arange(0, self.ground.shape[1-axis], 5*s):
                line = np.array([[0, 54], [self.panel, self.h-61]])
                line[:, axis] = v
                _poly(self.ground, line, (57, 45, 31))

    def render(self, frame, mat, boxes):
        left = frame.bgr.copy()
        right = self.ground.copy()
        cameras = {}
        for j, (mapping, zone, mask, color) in enumerate(self.layers):
            secondary = self.dual and j == 1
            local = self.road.main if secondary else self.road
            transform = self.road.main_matrices[frame.time_s] if secondary else mat
            if transform is None:
                if j == 0 or self.dual:
                    offset = j*self.panel//2
                    _label(right, "Registration lost", offset+40, self.h//2, WHITE, .53)
                continue
            h = local.h @ transform
            camera = np.linalg.inv(h)
            cameras[j] = camera
            road = cv2.warpPerspective(frame.bgr, mapping @ h, (self.panel, self.h),
                                       borderValue=INK)
            cv2.copyTo(cv2.addWeighted(road, .6, right, .4, 0), mask, right)
            _poly(left, np.clip(project(camera, zone), -1e5, 1e5), color, closed=True)
            _poly(right, project(mapping, zone), color, closed=True)
        n, tags = 0, []
        for k, b in sorted(boxes.items(), key=lambda pair: bool(pair[1]["zone"])):
            x, y, r, bottom = b["box"]
            color = {"calibrated": TEAL, "extended": AMBER, "main": AMBER, "": BLUE}[b["zone"]]
            valid = b.get("speed") is not None
            n += int(valid)
            name = f"#{k}"
            tag = name + (f"  {b['speed']:.1f}" if valid else "")
            cv2.rectangle(left, (x, y), (r, bottom), color, 2 if b["zone"] else 1, cv2.LINE_AA)
            tags.append((valid, b["box"], tag, color))
            if not b["zone"]:
                continue
            j = int(b["zone"] in ("extended", "main"))
            mapping = self.layers[j][0]
            camera = cameras[j]
            pos = project(mapping, b["xy"])
            pixel = tuple(np.rint(project(camera, b["xy"])).astype(int))
            cv2.circle(left, pixel, 5, color, -1, cv2.LINE_AA)
            trail = self.trails[k, b["segment"]]
            if trail and frame.time_s-trail[-1][0] > .08:
                trail.clear()
            trail.append((frame.time_s, pos))
            while frame.time_s-trail[0][0] > 1.2:
                trail.popleft()
            path = [p for _, p in trail]
            _poly(right, path, INK, 6)
            _poly(right, path, color, 3)
            if "future" in b:
                dest = project(mapping, b["future"])
                if self.dual:
                    dest[0] = np.clip(dest[0], j*self.panel/2+2, (j+1)*self.panel/2-2)
                for a in np.arange(0, 1, .15):
                    _poly(right, [pos+a*(dest-pos), pos+(a+.08)*(dest-pos)], WHITE, 2)
            point = tuple(np.rint(pos).astype(int))
            cv2.circle(right, point, 7, INK, -1, cv2.LINE_AA)
            cv2.circle(right, point, 5, color, -1, cv2.LINE_AA)
            edge = (j+1)*self.panel/2 if self.dual else self.panel
            dx = 9 if point[0] < edge-63 else -49
            _label(right, name, point[0]+dx, point[1]-7, INK, .55, 4)
            _label(right, name, point[0]+dx, point[1]-7, WHITE, .55)
        cv2.rectangle(right, (0, 0), (self.panel, 56), INK, -1)
        _label(right, f"{frame.time_s:05.2f} s    |    {len(boxes)} tracked    |    {n} speeds",
               20, 36, WHITE, .69, 2)
        cv2.rectangle(right, (0, self.h-61), (self.panel, self.h), INK, -1)
        if self.dual:
            _poly(right, [[self.panel//2, 60], [self.panel//2, self.h-65]], (103, 84, 62))
            _label(right, "Left road", 18, self.h-37, TEAL)
            _label(right, "Main road", 139, self.h-37, AMBER)
            _label(right, "ID only", 275, self.h-37, BLUE)
            _label(right, "Trial km/h", 368, self.h-37, WHITE)
        else:
            _label(right, "Trial km/h", 18, self.h-37, TEAL)
            if self.road.extra is not None:
                _label(right, "Extrapolated", 148, self.h-37, AMBER)
            _label(right, "ID only", 298, self.h-37, BLUE)
        _label(right, f"Dashed    +{self.horizon:g} s forecast", 18, self.h-12, WHITE)
        length = 5 * 10**np.floor(np.log10(self.panel*.24 / (5*self.canvas[0, 0])))
        _poly(right, [[self.panel-20-length*self.canvas[0, 0], self.h-16],
                      [self.panel-20, self.h-16]], WHITE, 3)
        _label(right, f"{length:g} m", self.panel-63, self.h-32, WHITE)
        _labels(left, tags)
        return np.hstack([left, right])


def render_movie(video, road, matrices, folder, horizons, has_states):
    ticks, rows = _load(folder, matrices, horizons, has_states)
    view = TrafficView(road, horizons[0])
    writer = PreviewWriter(folder / "traffic.mp4")
    try:
        for i, (f, t, boxes) in enumerate(zip(frames(video, 0), ticks, rows, strict=True)):
            if t != f.time_s:
                raise ValueError("回放与原片时间不符。")
            canvas = view.render(f, matrices[t], boxes)
            writer.write(t, canvas)
            if i % 450 == 0:
                print(f"多车视频已渲染 {i+1} 帧", flush=True)
    finally:
        writer.close()


def export_summary(folder, rows, ticks, horizons):
    """One row per track and zone. Avoid weighting all traffic by a parked car."""
    by_id = defaultdict(list)
    for t, boxes in zip(ticks, rows, strict=True):
        for k, b in boxes.items():
            if b["zone"]:
                by_id[k, b["zone"]].append((t, b))
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        header = ["vehicle_id", "zone", "first_s", "last_s", "observations",
                  "speed_samples", "mean_kmh", "median_kmh"]
        for h in horizons:
            header.extend([f"count_{h:g}s", f"mean_error_{h:g}s_m"])
        writer.writerow(header)
        for (k, zone), samples in by_id.items():
            speeds = [b["speed"] for _, b in samples if b["speed"] is not None]
            row = [k, zone, samples[0][0], samples[-1][0], len(samples), len(speeds),
                   np.mean(speeds) if speeds else "", np.median(speeds) if speeds else ""]
            for h in horizons:
                errors = [b["errors"][h]["distance"] for _, b in samples if h in b["errors"]]
                row.extend([len(errors), np.mean(errors) if errors else ""])
            writer.writerow(row)
    index = max(range(len(ticks)),
                key=lambda i: sum(b.get("speed") is not None for b in rows[i].values()))
    source = frames(folder / "traffic.mp4", ticks[index] - .0001)
    try:
        sample = next(source)
        jpg = cv2.imencode(".jpg", sample.bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        (folder / "preview.jpg").write_bytes(jpg.tobytes())
    finally:
        source.close()


def export_page(road, matrices, folder, horizons, has_states):
    ticks, rows = _load(folder, matrices, horizons, has_states)
    view = TrafficView(road, horizons[0])
    export_summary(folder, rows, ticks, horizons)
    # Reuse the MP4 instead of embedding individual JPEGs or requiring an HTTP server.
    joins = []
    if (folder / "association.csv").is_file():
        joins = [dict(k=r["final_id"], start=float(r["from_s"]), end=float(r["to_s"]))
                 for r in _rows(folder / "association.csv") if r["action"] == "join"]
    notes = [r.scale_note for r in (road.scene, road.main) if r and r.scale_note]
    metadata = folder / "tracking.json"
    run = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    tracker = run.get("tracker", "lk")
    payload = dict(tracker=tracker, reseed=run.get("reseed", False), ticks=ticks, rows=rows, horizons=horizons, joins=joins, note=" ".join(notes),
                   mainCanvas=view.main_canvas.tolist() if view.dual else None,
                   valid=[m is not None or (view.dual and road.main_matrices[t] is not None)
                          for t, m in matrices.items()],
                   canvas=view.canvas.tolist(), width=view.w, panel=view.panel, height=view.h,
                   movie=base64.b64encode((folder / "traffic.mp4").read_bytes()).decode("ascii"))
    serialized = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    page = player_template(multi=True).replace("{{data}}", serialized.replace("<", "\\u003c"))
    target = folder / "index.html"
    target.write_text(page, encoding="utf-8")
    print(f"已生成完整多车回放 {target}")


def export_traffic(video, road, matrices, folder, horizons, has_states):
    render_movie(video, road, matrices, folder, horizons, has_states)
    export_page(road, matrices, folder, horizons, has_states)
