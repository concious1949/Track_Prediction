"""Whole-video tracking, registered contact points and per-car motion reports."""

import csv
import json
import shutil
from time import perf_counter
from dataclasses import replace

import cv2
import numpy as np

from .association import associate, detections_by_time, reconnect
from .trackers import load_tracker
from .geometry import Scene, project
from .motion import MotionEstimator, Observation
from .reports import save_tracks, write_reports
from .stabilization import PanStabilizer, make_stabilizer, save_alignments
from .video import frames
from .yolox import YoloX, detect_video


class MeasurementRoad:
    """Right and left use independent local coordinate systems and reference frames."""

    def __init__(self, scene, extra=None, *, main=None, main_matrices=None):
        if main is not None and (extra is not None or main.image_size != scene.image_size):
            raise ValueError("主路须与原片尺寸相同，且不能同时使用外推区。")
        self.main, self.main_matrices = main, main_matrices
        self.scene, self.h = scene, scene.h
        self.extra = None
        if extra is not None:
            l, b, r, t = extra
            if not (np.isfinite(extra).all() and l < r and b < t):
                raise ValueError("外推范围需按最小 x、最小 y、最大 x、最大 y 给出。")
            self.extra = np.array([[l, b], [r, b], [r, t], [l, t]], dtype=float)
            corners = project(np.linalg.inv(scene.h), self.extra)
            z = corners @ self.h[2, :2] + self.h[2, 2]
            if z.min() <= 0 <= z.max():
                raise ValueError("外推范围跨过了投影奇点。")
            self.extra_pixels = corners.astype(np.float32)

    def zone(self, uv):
        if self.scene.contains(uv):
            return "calibrated"
        if self.extra is not None and cv2.pointPolygonTest(
                self.extra_pixels, tuple(map(float, uv)), False) >= 0:
            return "extended"
        return ""

    def contains(self, uv):
        return bool(self.zone(uv))

    def candidates(self, time, left):
        if left is not None:
            yield self, left, self.zone
        if self.main is not None:
            right = self.main_matrices[time]
            if right is not None:
                yield self.main, right, self.main_zone

    def main_zone(self, uv):
        return "main" if self.main.contains(uv) else ""

    def locate(self, time, left, uv):
        for area, matrix, identify in self.candidates(time, left):
            aligned = project(matrix, uv)
            zone = identify(aligned)
            if zone:
                return zone, area, aligned
        return None


class RoadMotions:
    """Reinitialize on a change of local coordinate system, keeping segment IDs unique."""

    def __init__(self, model, kalman):
        self.model, self.kalman = model, kalman
        self.current = {}
        self.last_segment = {}

    def update(self, k, zone, area, obs):
        if k not in self.current or self.current[k][0] != zone:
            offset = self.last_segment.get(k, 0)
            estimator = MotionEstimator(area, model=self.model, kalman=self.kalman)
            self.current[k] = zone, estimator, offset
        _, estimator, offset = self.current[k]
        state = estimator.update(obs)
        self.last_segment[k] = offset + state.segment
        return replace(state, segment=self.last_segment[k], zone=zone)


def read_registration(path):
    matrices = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["time_s"])
            if t in matrices:
                raise ValueError("同一帧出现重复的稳像记录。")
            matrices[t] = (np.array([[float(row[f"s{i}{j}"]) for j in range(3)]
                                     for i in range(3)]) if row["status"] == "ok" else None)
    return matrices


def _visible(box, size):
    # A cropped bumper produces a spurious slowdown at the edge of the image.
    w, h = size
    l, t, r, b = box.rect
    return min(l, t, w-r) > 5 and h-b > 9


def _corners(previous, old):
    l, t, r, b = old.rect.astype(int)
    dx, dy = max(2, (r-l)//7), max(2, (b-t)//7)
    crop = previous[t+dy:b-dy, l+dx:r-dx]
    if not crop.size:
        return None
    pts = cv2.goodFeaturesToTrack(crop, 35, .012, 4)
    if pts is None or len(pts) < 5:
        return None
    return pts + np.float32([l+dx, t+dy])


def _lk(previous, gray, pts, old, box):
    shift = (box.rect[:2]+box.rect[2:]-old.rect[:2]-old.rect[2:])/2
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(
        previous, gray, pts, pts + shift.astype(np.float32), maxLevel=2,
        winSize=(17, 17), flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if nxt is None or ok is None:
        return pts, np.zeros(len(pts), dtype=bool)
    return nxt, ok.ravel().astype(bool) & np.isfinite(nxt).all(axis=(1, 2))


def _correct(pts, nxt, valid, foot, box):
    """Use identical consensus, drift checks and box blending for both trackers."""
    if valid.sum() < 5:
        return box.foot, "few_visible"
    affine, mask = cv2.estimateAffinePartial2D(pts[valid], nxt[valid],
                                              method=cv2.RANSAC, ransacReprojThreshold=2)
    if affine is None or mask is None or mask.sum() < max(5, valid.sum()*.5):
        return box.foot, "weak_consensus"
    estimate = affine[:, :2] @ foot + affine[:, 2]
    if np.any(np.abs(estimate-box.foot) > 3 + .1*(box.rect[2:]-box.rect[:2])):
        return box.foot, "drift"
    return .88*estimate + .12*box.foot, "tracked"


def _contacts(previous, gray, history, boxes, backend):
    """Keep each vehicle’s point identity independent of the order in a joint batch."""
    persistent = getattr(backend, "persistent", False)
    result, seeds = {}, {}
    for k, box in boxes.items():
        if k not in history:
            result[k] = box.foot, "start", 0, 0
            continue
        pts = backend.previous_points(k) if persistent else None
        if pts is None:
            pts = _corners(previous, history[k][0])
        if pts is None:
            result[k] = box.foot, "few_corners", 0, 0
        else:
            seeds[k] = pts
    batch = {}
    if seeds and hasattr(backend, "advance_many"):
        batch = backend.advance_many(seeds)
    elif backend is not None and seeds and not persistent:
        xy, visible = backend.advance(np.concatenate(list(seeds.values())))
    offset = 0
    for k, pts in seeds.items():
        old, foot = history[k]
        if backend is None:
            nxt, valid = _lk(previous, gray, pts, old, boxes[k])
        elif batch:
            nxt, valid = batch[k]
        elif persistent:
            nxt, valid = backend.advance(pts, key=k)
        else:
            end = offset + len(pts)
            nxt, valid = xy[offset:end], visible[offset:end]
            offset = end
        uv, status = _correct(pts, nxt, valid, foot, boxes[k])
        result[k] = uv, status, len(pts), int(valid.sum())
    return result


class ContactGate:
    """Reject abrupt changes of a box edge without inventing a replacement fix."""

    def __init__(self):
        self.recent = {}

    def accept(self, k, t, xy):
        points = self.recent.setdefault(k, [])
        points[:] = [(s, p) for s, p in points if t-s <= .25]
        if points:
            s, last = points[-1]
            dt = t-s
            if np.linalg.norm(xy-last) > .65 + 45*dt:
                return False
            start, first = points[0]
            if s-start >= .1 and dt <= .12:
                estimate = last + (last-first) * dt/(s-start)
                if np.linalg.norm(xy-estimate) > .8 + 5*dt:
                    return False
        points.append((t, xy))
        return True


def measure(video, road, tracks, matrices, folder, *, model="cv", kalman=False, backend=None):
    start = perf_counter()
    motions = RoadMotions(model, kalman)
    right_points = []
    states, raw, aligned = [], [], []
    previous, history = None, {}
    gate = ContactGate()
    with (folder / "boxes.csv").open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["time_s", "vehicle_id", "category", "score", "left", "top",
                         "right", "bottom", "u_px", "v_px", "zone", "point_status",
                         "queries", "visible", "box_zone", "box_x_m", "box_y_m"])
        count = 0
        for frame in frames(video, 0):
            t = frame.time_s
            if t not in matrices or frame.size != road.scene.image_size:
                raise ValueError("原片时间或尺寸与检测记录不匹配。")
            count += 1
            mat = matrices[t]
            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            if backend is not None:
                backend.push(frame)
            eligible, references = {}, {}
            for k, box in tracks[t].items():
                if _visible(box, frame.size):
                    loc = road.locate(t, mat, box.foot)
                    if loc:
                        zone, area, ref = loc
                        references[k] = (zone, *project(area.h, ref))
                        eligible[k] = box
            contacts = _contacts(previous, gray, history, eligible, backend)
            new = {}
            for k, box in tracks[t].items():
                zone = ""
                uv, status, n, visible = contacts.get(k, (box.foot, "outside", 0, 0))
                if k in contacts:
                    location = road.locate(t, mat, uv)
                    if location:
                        name, area, ref_uv = location
                        if gate.accept((k, name), t, project(area.h, ref_uv)):
                            zone = name
                            new[k] = box, uv
                            point = Observation(t, k, *ref_uv)
                            (right_points if zone == "main" else aligned).append(point)
                            states.append(motions.update(k, zone, area, point))
                raw.append(Observation(t, k, *uv))
                writer.writerow([t, k, box.category, box.score, *box.rect, *uv, zone,
                                 status, n, visible, *references.get(k, ("", "", ""))])
            if getattr(backend, "persistent", False):
                backend.retain({k for k in new if contacts[k][1] == "tracked"})
            previous, history = gray, new
            if count % 300 == 0:
                print(f"落地点估计 {count}/{len(matrices)} 帧，耗时 {perf_counter()-start:.1f} s", flush=True)
        if count != len(matrices):
            raise ValueError("稳像记录和原片总帧数不符。")
    save_tracks(folder / "tracks.csv", raw)
    save_tracks(folder / "tracks_aligned.csv", aligned)
    if road.main is not None:
        save_tracks(folder / "tracks_main_aligned.csv", right_points)
    print(f"原片 {count} 帧，确认 {len({o.vehicle_id for o in raw})} 段轨迹，"
          f"同帧最多 {max(map(len, tracks.values()))} 个编号。", flush=True)
    stats = dict(tracker=backend.name if backend is not None else "lk",
                 frames=count, model=model, kalman=kalman, measure_s=perf_counter()-start)
    if backend is not None:
        stats.update(backend.stats())
    print(f"解码、点追踪与运动估计共 {stats['measure_s']:.2f} s", flush=True)
    (folder / "tracking.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return states


def cache_signature(args, scene):
    """Block reuse across different videos, calibrations or stabilization masks."""
    info = args.video.stat()
    signature = {"file": args.video.name, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
            "resolution": list(scene.image_size), "pixels": scene.image_points.tolist(),
            "metres": scene.ground_m.tolist(), "reference": scene.reference_s,
            "override": args.reference,
            "regions": json.loads(args.regions.read_text(encoding="utf-8-sig")) if args.regions else None}
    if args.main_scene is not None:
        signature["main"] = json.loads(args.main_scene.read_text(encoding="utf-8-sig"))
        signature["main_regions"] = (json.loads(args.main_regions.read_text(encoding="utf-8-sig"))
                                     if args.main_regions else None)
    return signature


def run_multi(args, scene):
    from .traffic_view import export_traffic

    cv2.setNumThreads(min(12, cv2.getNumThreads()))
    folder = args.out
    if args.main_regions and not args.main_scene:
        raise ValueError("--main-regions 需要同时指定 --main-scene。")
    main = Scene.load(args.main_scene) if args.main_scene else None
    road = MeasurementRoad(scene, args.extra_zone, main=main)
    if main is not None:
        print("主路标定说明　", main.scale_note or "独立参考帧")
    manifest = folder / "source.json"
    signature = cache_signature(args, scene)
    backend = load_tracker(args.tracker, args.tracker_weights, args.device,
                           reseed=args.tapnext_reseed)
    if args.reuse or args.reuse_from:
        cache = args.reuse_from or folder
        source = cache / "source.json"
        if not source.is_file() or json.loads(source.read_text(encoding="utf-8")) != signature:
            raise ValueError("检测缓存和原片或标定不符，请去掉复用参数重新运行。")
        if args.reuse_from:
            if cache.resolve() == folder.resolve():
                raise ValueError("--reuse-from 和 --out 需用不同目录，原地更新请用 --reuse。")
            files = ["alignment.csv", "detections.csv"]
            if main is not None:
                files.append("alignment_main.csv")
            folder.mkdir(parents=True, exist_ok=True)
            manifest.write_text("null", encoding="utf-8")
            for name in files:
                shutil.copyfile(cache / name, folder / name)
            shutil.copyfile(source, manifest)
    else:
        reg = make_stabilizer(args.video, scene, args.reference, args.regions)
        detector = YoloX(args.weights)
        folder.mkdir(parents=True, exist_ok=True)
        manifest.write_text("null", encoding="utf-8")
        if main is not None:
            stabilizer = PanStabilizer(make_stabilizer(args.video, main, None, args.main_regions))
            checks = [stabilizer.register(f) for f in frames(args.video, 0)]
            save_alignments(folder / "alignment_main.csv", checks)
            print(f"主路稳像通过 {sum(c.matrix is not None for c in checks)}/{len(checks)} 帧。")
        detect_video(args.video, scene, PanStabilizer(reg), detector, folder)
        manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    matrices = read_registration(folder / "alignment.csv")
    tracks = associate(matrices, detections_by_time(folder / "detections.csv"))
    if main is not None:
        road.main_matrices = read_registration(folder / "alignment_main.csv")
        if road.main_matrices.keys() != matrices.keys():
            raise ValueError("主路与左侧稳像时间戳不一致。")
    if not args.no_reconnect:
        tracks = reconnect(tracks, road.main_matrices or matrices, folder / "association.csv")
    else:
        (folder / "association.csv").write_text("action,before_id,after_id,final_id,from_s,to_s\n",
                                                encoding="utf-8")
    states = measure(args.video, road, tracks, matrices, folder,
                     model=args.model, kalman=args.kalman, backend=backend)
    if states:
        write_reports(folder, states, args.horizons, args.limit)
    else:
        print("没有可测速的车辆，仅输出跟踪框和编号。")
    export_traffic(args.video, road, matrices, folder, args.horizons, bool(states))
