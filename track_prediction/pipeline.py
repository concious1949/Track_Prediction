"""The video path is optional. Saved tracks also work without OpenCV or PyAV."""

import json
from contextlib import closing
from itertools import chain

import cv2

from .geometry import Scene, points
from .motion import MotionEstimator
from .preview import Preview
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
    scene.save(output)
    print(f"已保存 {len(ground)} 组标定点到 {output}")


def track(video, start_s, duration_s, scene: Scene | None, output, horizon, limit_kmh):
    observations, states = [], []
    estimator = MotionEstimator(scene) if scene is not None else None
    with closing(frames(video, start_s, duration_s)) as stream:
        first = _first(stream)
        if scene is not None and first.size != scene.image_size:
            raise ValueError("原片尺寸与标定不符，请用当前视频重新标定。")
        tracker: VehicleTracker = OpticalFlowTracker(select_vehicle(first))
        left, _ = fitted(first.bgr, 900, 600)
        preview = Preview(scene, left.shape[0], horizon, limit_kmh)
        try:
            for frame in chain((first,), stream):
                obs = tracker.update(frame)
                observations.append(obs)
                state = estimator.update(obs) if estimator is not None else None
                if state is not None:
                    states.append(state)
                if not preview.show(frame, obs, state):
                    break
        except LostTrack as exc:
            if not observations:
                raise ValueError(str(exc)) from exc
            print(f"{exc} 已停止追踪，保留此前的观测。")
        finally:
            cv2.destroyAllWindows()
    save_tracks(output / "tracks.csv", observations)
    print(f"已保存像素轨迹到 {output / 'tracks.csv'}")
    return states
