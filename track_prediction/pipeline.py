"""The video path is optional. Saved tracks also work without OpenCV or PyAV."""

import json
from contextlib import closing, ExitStack
from itertools import chain

import cv2

from .trackers import load_tracker
from .geometry import Scene, points
from .motion import MotionEstimator
from .preview import Preview, PreviewWriter
from .stabilization import save_results
from .reports import save_tracks
from .tracking import LostTrack, OpticalFlowTracker, VehicleTracker
from .video import fitted, frames, select_scene, select_vehicle


def _first(stream):
    first = next(stream, None)
    if first is None:
        raise ValueError("所选时间范围内没有可解码的视频帧。")
    return first


def calibrate(video, start_s, ground_path, output):
    ground = points(json.loads(ground_path.read_text(encoding="utf-8-sig")))
    with closing(frames(video, start_s)) as stream:
        first = _first(stream)
    scene = select_scene(first, ground)
    scene.reference_s = first.time_s
    scene.save(output)
    print(f"已保存 {len(ground)} 组标定点到 {output}")


def track(video, start_s, duration_s, scene: Scene | None, output, horizon, limit_kmh,
          *, model="cv", kalman=False, stabilizer=None, box=None, display=True,
          save_preview=False, tracker_name="lk", tracker_weights=None, device="auto"):
    if not display and box is None:
        raise ValueError("--no-preview 需要提供 --box X Y W H。")
    observations, states, aligned, diagnostics = [], [], [], []
    estimator = MotionEstimator(scene, model=model, kalman=kalman) if scene is not None else None
    with ExitStack() as stack:
        stream = stack.enter_context(closing(frames(video, start_s, duration_s)))
        first = _first(stream)
        if scene is not None and first.size != scene.image_size:
            raise ValueError("原片尺寸与标定不符，请用当前视频重新标定。")
        if box is None:
            box = select_vehicle(first)
        x, y, w, h = box
        if min(x, y) < 0 or min(w, h) < 8 or x+w > first.size[0] or y+h > first.size[1]:
            raise ValueError("初始车辆框尺寸过小或超出原图。")
        backend = load_tracker(tracker_name, tracker_weights, device)
        tracker: VehicleTracker = OpticalFlowTracker(box, point_tracker=backend)
        if display or save_preview:
            left, _ = fitted(first.bgr, 900, 600)
            preview = Preview(scene, left.shape[0], horizon, limit_kmh)
        if save_preview:
            writer = stack.enter_context(closing(PreviewWriter(output / "preview.mp4")))
        try:
            for frame in chain((first,), stream):
                obs = tracker.update(frame)
                observations.append(obs)
                alignment = None
                measurement = obs
                if stabilizer is not None:
                    alignment = stabilizer.register(frame)
                    diagnostics.append(alignment)
                    measurement = alignment.transform(obs)
                    if measurement is not None:
                        aligned.append(measurement)
                state = None
                if estimator is not None and measurement is not None:
                    state = estimator.update(measurement)
                    if state is not None:
                        states.append(state)
                if display or save_preview:
                    canvas = preview.render(frame, obs, state, alignment)
                    if save_preview:
                        writer.write(frame.time_s, canvas)
                    if display and not preview.show_canvas(canvas):
                        break
        except LostTrack as exc:
            if not observations:
                raise ValueError(str(exc)) from exc
            print(f"{exc} 已停止追踪，保留此前的观测。")
        finally:
            if display:
                cv2.destroyAllWindows()
    save_tracks(output / "tracks.csv", observations)
    print(f"已保存像素轨迹到 {output / 'tracks.csv'}")
    if stabilizer is not None:
        save_results(output, aligned, diagnostics)
    return states
