"""Side-by-side camera and metric views for the selected vehicle."""

import cv2
import numpy as np

from .geometry import Scene, project
from .motion import Observation, State
from .video import Frame, fitted

HISTORY = (115, 230, 70)
FORECAST = (255, 180, 20)
OVER_LIMIT = (50, 60, 255)


class Preview:
    title = "Vehicle tracking - ESC: finish"

    def __init__(self, scene: Scene | None, height: int, horizon: float, limit_kmh):
        self.scene = scene
        self.horizon = horizon
        self.limit_kmh = limit_kmh
        self.trail = []
        self.segment = None
        if scene is None:
            return
        width = 360
        lo, hi = scene.ground_m.min(axis=0), scene.ground_m.max(axis=0)
        scale = min((width - 36) / (hi[0]-lo[0]), (height - 48) / (hi[1]-lo[1]))
        cx, cy = (lo + hi) / 2
        self.to_canvas = np.array([
            [scale, 0, width/2 - cx*scale],
            [0, -scale, height/2 + cy*scale],
            [0, 0, 1],
        ])
        # Inverse mapping is constant while the camera stays fixed.
        v, u = np.indices((height, width))
        inverse = np.linalg.inv(self.to_canvas @ scene.h)
        coords = np.stack((u, v, np.ones_like(u)), axis=-1) @ inverse.T
        z = coords[..., 2:]
        self.map_xy = np.divide(coords[..., :2], z, out=np.full((height, width, 2), -1.0),
                                where=np.abs(z) > 1e-9).astype(np.float32)
        self.scale = scale

    def _road_view(self, frame, state, color):
        right = cv2.remap(frame.bgr, self.map_xy, None, cv2.INTER_LINEAR)
        if state is not None:
            if state.segment != self.segment:
                self.trail.clear()
                self.segment = state.segment
            here = project(self.to_canvas, state.xy_m)
            self.trail.append(here)
            if state.speed_kmh is not None:
                end = project(self.to_canvas, state.predict(self.horizon))
                for p in np.linspace(here, end, 9)[1:]:
                    cv2.circle(right, tuple(np.rint(p).astype(int)), 3, FORECAST, -1)
            cv2.polylines(right, [np.rint(self.trail).astype(np.int32)], False, HISTORY, 2)
            cv2.circle(right, tuple(np.rint(here).astype(int)), 5, color, -1)

        bar = 10 ** np.floor(np.log10(100 / self.scale))
        cv2.rectangle(right, (0, 0), (360, 34), (20, 26, 32), -1)
        cv2.line(right, (12, 20), (12+round(bar*self.scale), 20), (255, 255, 255), 2)
        cv2.putText(right, f"{bar:g} m    Forecast +{self.horizon:g} s", (120, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, FORECAST, 1, cv2.LINE_AA)
        return right

    def show(self, frame: Frame, obs: Observation, state: State | None) -> bool:
        small, ratio = fitted(frame.bgr, 900, 600)
        left = small.copy()
        pixel = tuple(np.rint(np.array([obs.u_px, obs.v_px]) / ratio).astype(int))
        color = HISTORY
        label = "Pixel track"
        if self.scene is not None:
            hull = np.rint(self.scene.hull / ratio).astype(np.int32)
            cv2.polylines(left, [hull], True, (0, 205, 245), 1, cv2.LINE_AA)
            label = "Outside calibration" if state is None else "Estimating speed"
        if state is not None and state.speed_kmh is not None:
            label = f"{state.speed_kmh:.1f} km/h"
            if self.limit_kmh is not None and state.speed_kmh > self.limit_kmh:
                color = OVER_LIMIT
        cv2.circle(left, pixel, 5, color, -1)
        cv2.rectangle(left, (0, 0), (345, 38), (20, 26, 32), -1)
        cv2.putText(left, f"{frame.time_s:.2f} s   {label}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        canvas = left
        if self.scene is not None:
            canvas = np.hstack([left, self._road_view(frame, state, color)])
        cv2.imshow(self.title, canvas)
        key = cv2.waitKey(1) & 0xff
        return key != 27 and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1
