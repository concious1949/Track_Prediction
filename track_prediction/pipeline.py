"""The video path is optional. Saved tracks also work without OpenCV or PyAV."""

import json
from collections import OrderedDict
from contextlib import closing
from datetime import datetime, timezone
from itertools import chain

import cv2

from .diagnostics import runtime_info, save_diagnostics, save_run_record
from .geometry import Scene, points
from .motion import MotionEstimator
from .preview import Preview
from .reports import save_tracks
from .trackers.base import LostTrack
from .trackers.factory import create_tracker, needs_box
from .video import fitted, frames, select_scene, select_vehicle


FRAME_CACHE = 64


def _first(stream):
    first = next(stream, None)
    if first is None:
        raise ValueError("所选时间范围内没有可解码的视频帧。")
    return first


def _time_key(time_s):
    return round(float(time_s), 6)


def calibrate(video, start_s, ground_path, output):
    ground = points(json.loads(ground_path.read_text(encoding="utf-8-sig")))
    with closing(frames(video, start_s)) as stream:
        first = _first(stream)
    scene = select_scene(first, ground)
    scene.save(output)
    print(f"已保存 {len(ground)} 组标定点到 {output}")


def track(video, start_s, duration_s, scene: Scene | None, output, horizon,
          limit_kmh, tracker_name="optical_flow", weights=None, device="auto",
          vehicle_id="1"):
    observations, states, diagnostics = [], [], []
    estimator = MotionEstimator(scene) if scene is not None else None
    last_time = {}
    states_by_time = OrderedDict()
    frame_cache = OrderedDict()
    frames_processed = 0
    box = None
    first = None
    tracker = None
    preview = None
    streaming = True
    stop = False
    flushed = False

    def consume(updates, current_frame=None, show=True):
        nonlocal stop
        shown = set()
        for update in updates:
            diagnostics.append(update)
            obs = update.observation()
            if obs is None:
                continue
            previous = last_time.get(update.vehicle_id)
            if previous is not None and update.time_s <= previous + 1e-9:
                continue
            last_time[update.vehicle_id] = update.time_s
            observations.append(obs)
            state = estimator.update(obs) if estimator is not None else None
            if state is not None:
                states.append(state)
            key = _time_key(update.time_s)
            if key not in states_by_time:
                states_by_time[key] = (obs, state)
            if show and preview is not None and not stop and key not in shown:
                frame = frame_cache.get(key, current_frame)
                if frame is not None:
                    # The current preview draws one vehicle at a time. Multi-car
                    # display is left to the graphics module.
                    shown.add(key)
                    if not preview.show(frame, obs, state):
                        stop = True

    with closing(frames(video, start_s, duration_s)) as stream:
        first = _first(stream)
        if scene is not None and first.size != scene.image_size:
            raise ValueError("原片尺寸与标定不符，请用当前视频重新标定。")
        if needs_box(tracker_name):
            box = select_vehicle(first)
        tracker = create_tracker(
            tracker_name, first, box=box, weights=weights, device=device,
            vehicle_id=vehicle_id,
        )
        streaming = bool(getattr(tracker, "streaming", True))
        if streaming:
            preview = Preview(scene, fitted(first.bgr, 900, 600)[0].shape[0],
                              horizon, limit_kmh)
        try:
            for frame in chain((first,), stream):
                frames_processed += 1
                if streaming:
                    key = _time_key(frame.time_s)
                    frame_cache[key] = frame
                    frame_cache.move_to_end(key)
                    while len(frame_cache) > FRAME_CACHE:
                        frame_cache.popitem(last=False)
                updates = tracker.push(frame)
                consume(updates, current_frame=frame, show=streaming)
                if stop:
                    break
            if not flushed:
                updates = tracker.flush()
                flushed = True
                consume(updates, current_frame=None,
                        show=streaming and not stop)
        except LostTrack as exc:
            if not observations:
                raise ValueError(str(exc)) from exc
            print(f"{exc} 已停止追踪，保留此前的观测。")
            if not flushed:
                try:
                    updates = tracker.flush()
                    flushed = True
                    consume(updates, current_frame=None, show=False)
                except LostTrack:
                    pass
        finally:
            cv2.destroyAllWindows()

    if not streaming and states_by_time:
        # Offline models only answer on flush. Decode once more to show the
        # existing preview at the source frame time of each result.
        preview = Preview(scene, fitted(first.bgr, 900, 600)[0].shape[0],
                          horizon, limit_kmh)
        with closing(frames(video, start_s, duration_s)) as replay:
            for frame in replay:
                entry = states_by_time.get(_time_key(frame.time_s))
                if entry is None:
                    continue
                obs, state = entry
                if not preview.show(frame, obs, state):
                    break
        cv2.destroyAllWindows()

    save_tracks(output / "tracks.csv", observations)
    print(f"已保存像素轨迹到 {output / 'tracks.csv'}")
    save_diagnostics(output / "tracker_diagnostics.csv", diagnostics)
    tracker_info = tracker.info() if hasattr(tracker, "info") else {}
    reference_points = getattr(tracker, "reference_points", None)
    save_run_record(output / "run.json", {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tracker": tracker_name,
        "tracker_info": tracker_info,
        "device": tracker_info.get("device", device),
        "video": str(video),
        "start_s": start_s,
        "duration_s": duration_s,
        "image_size": list(first.size),
        "selection_box_xywh": None if box is None else [int(v) for v in box],
        "vehicle_id": vehicle_id,
        "initial_points": None if reference_points is None else int(len(reference_points)),
        "frames_processed": frames_processed,
        "observations": len(observations),
        "diagnostic_rows": len(diagnostics),
        "preview_horizon_s": horizon,
        "over_limit_kmh": limit_kmh,
        "runtime": runtime_info(),
    })
    if not observations:
        raise ValueError("没有生成任何像素轨迹观测，请检查选框、权重、设备或追踪器日志。")
    return states
