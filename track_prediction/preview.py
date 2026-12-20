"""Side-by-side camera and metric views for the selected vehicle."""

from fractions import Fraction

import av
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

    def _road_view(self, frame, state, color, alignment=None):
        if alignment is None:
            right = cv2.remap(frame.bgr, self.map_xy, None, cv2.INTER_LINEAR)
        elif alignment.matrix is None:
            right = np.zeros((*self.map_xy.shape[:2], 3), np.uint8)
        else:
            # Map directly into the road view, with a single image resampling.
            h = self.to_canvas @ self.scene.h @ alignment.matrix
            right = cv2.warpPerspective(frame.bgr, h, self.map_xy.shape[1::-1])
        if state is not None:
            if state.segment != self.segment:
                self.trail.clear()
                self.segment = state.segment
            here = project(self.to_canvas, state.position_m)
            self.trail.append(here)
            if state.speed_kmh is not None:
                for dt in np.linspace(0, self.horizon, 9)[1:]:
                    p = project(self.to_canvas, state.predict(dt))
                    cv2.circle(right, tuple(np.rint(p).astype(int)), 3, FORECAST, -1)
            cv2.polylines(right, [np.rint(self.trail).astype(np.int32)], False, HISTORY, 2)
            cv2.circle(right, tuple(np.rint(here).astype(int)), 5, color, -1)

        bar = 10 ** np.floor(np.log10(100 / self.scale))
        cv2.rectangle(right, (0, 0), (360, 34), (20, 26, 32), -1)
        cv2.line(right, (12, 20), (12+round(bar*self.scale), 20), (255, 255, 255), 2)
        cv2.putText(right, f"{bar:g} m    Forecast +{self.horizon:g} s", (120, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, FORECAST, 1, cv2.LINE_AA)
        return right

    def render(self, frame: Frame, obs: Observation, state: State | None, alignment=None):
        small, ratio = fitted(frame.bgr, 900, 600)
        left = small.copy()
        pixel = tuple(np.rint(np.array([obs.u_px, obs.v_px]) / ratio).astype(int))
        color = HISTORY
        label = "Pixel track"
        if alignment is not None and alignment.matrix is None:
            label = "Registration lost"
        elif self.scene is not None:
            boundary = self.scene.hull
            if alignment is not None:
                boundary = project(np.linalg.inv(alignment.matrix), boundary)
            hull = np.rint(boundary / ratio).astype(np.int32)
            cv2.polylines(left, [hull], True, (0, 205, 245), 1, cv2.LINE_AA)
            label = "Outside calibration" if state is None else "Estimating speed"
        if state is not None and state.speed_kmh is not None:
            label = f"{state.speed_kmh:.1f} km/h"
            if state.is_over_limit(self.limit_kmh):
                color = OVER_LIMIT
        cv2.circle(left, pixel, 5, color, -1)
        cv2.rectangle(left, (0, 0), (345, 38), (20, 26, 32), -1)
        cv2.putText(left, f"{frame.time_s:.2f} s   {label}", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
        canvas = left
        if self.scene is not None:
            canvas = np.hstack([left, self._road_view(frame, state, color, alignment)])
        if self.scene is not None and self.scene.scale_note:
            cv2.rectangle(canvas, (0, 38), (345, 66), (20, 26, 32), -1)
            cv2.putText(canvas, "Estimated scale / unverified", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (70, 205, 250), 1, cv2.LINE_AA)
        return canvas

    def show(self, frame: Frame, obs: Observation, state: State | None) -> bool:
        return self.show_canvas(self.render(frame, obs, state))

    def show_canvas(self, canvas):
        cv2.imshow(self.title, canvas)
        key = cv2.waitKey(1) & 0xff
        return key != 27 and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) >= 1


class PreviewWriter:
    """Silent H.264 preview. Preserve presentation times, including variable FPS."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.container = av.open(str(path), mode="w")
        self.stream = None
        self.time_base = Fraction(1, 90000)

    def write(self, time_s, canvas):
        height, width = canvas.shape[:2]
        if self.stream is None:
            self.origin = time_s
            self.stream = self.container.add_stream("libx264", rate=30)
            codec = self.stream.codec_context
            codec.width = width + width % 2
            codec.height = height + height % 2
            codec.pix_fmt = "yuv420p"
            codec.time_base = self.time_base
            codec.options = {"crf": "17", "preset": "fast"}
        padded = cv2.copyMakeBorder(canvas, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
        frame = av.VideoFrame.from_ndarray(padded, format="bgr24")
        frame.pts = round((time_s - self.origin) / self.time_base)
        frame.time_base = self.time_base
        self.container.mux(self.stream.encode(frame))

    def close(self):
        try:
            if self.stream is not None:
                self.container.mux(self.stream.encode())
        finally:
            self.container.close()
