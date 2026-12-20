"""Per-vehicle Kalman filter in the road plane, with actual sampling intervals."""

import numpy as np


# Starting assumptions for a fixed camera. Revisit these with annotated footage.
PIXEL_STD = 1.0
INITIAL_ACCEL_STD = 4.0  # m/s²
ACCEL_DENSITY = 0.5  # CV, white acceleration intensity in m²/s³
JERK_DENSITY = 1.0  # CA, white jerk intensity in m²/s⁵


def measurement_covariance(h, uv, xy):
    """Propagate independent pixel errors through the local homography Jacobian."""
    scale = h[2, :2] @ uv + h[2, 2]
    jacobian = (h[:2, :2] - np.outer(xy, h[2, :2])) / scale
    return PIXEL_STD**2 * (jacobian @ jacobian.T)


def _dynamics(dt, ca):
    """Integrate white acceleration (CV) or white jerk (CA) over dt seconds."""
    if ca:
        f = [[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]]
        q = JERK_DENSITY * np.array([
            [dt**5 / 20, dt**4 / 8, dt**3 / 6],
            [dt**4 / 8, dt**3 / 3, dt**2 / 2],
            [dt**3 / 6, dt**2 / 2, dt],
        ])
    else:
        f = [[1, dt], [0, 1]]
        q = ACCEL_DENSITY * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    # State order is x, y, vx, vy and optionally ax, ay.
    return np.kron(f, np.eye(2)), np.kron(q, np.eye(2))


class RoadKalman:
    """One continuous segment. Seed velocity from two fixes without assuming rest."""

    def __init__(self, position, covariance, ca):
        self.ca = ca
        self.x = np.zeros(6 if ca else 4)
        self.x[:2] = position
        self.p = np.zeros((len(self.x), len(self.x)))
        self.p[:2, :2] = covariance
        self.has_velocity = False

    def _initialize_velocity(self, dt, position, r):
        # v2 = (z2 - z1) / dt + a * dt / 2. The second measurement
        # contributes to both position and velocity, so they are correlated.
        self.x[2:4] = (position - self.x[:2]) / dt
        self.x[:2] = position
        self.p[2:4, 2:4] = (self.p[:2, :2] + r) / dt**2
        self.p[:2, :2] = r
        self.p[:2, 2:4] = self.p[2:4, :2] = r / dt
        if self.ca:
            a = INITIAL_ACCEL_STD**2 * np.eye(2)
            self.p[4:, 4:] = a
            self.p[2:4, 4:] = self.p[4:, 2:4] = a * dt / 2
            self.p[2:4, 2:4] += a * dt**2 / 4
        self.has_velocity = True

    def update(self, dt, position, r):
        if not self.has_velocity:
            self._initialize_velocity(dt, position, r)
            return

        f, q = _dynamics(dt, self.ca)
        x = f @ self.x
        p = f @ self.p @ f.T + q
        # Observations select just the first two coordinates.
        gain = np.linalg.solve(p[:2, :2] + r, p[:2, :]).T
        self.x = x + gain @ (position - x[:2])

        # Joseph form keeps the covariance stable across long sequences.
        correction = np.eye(len(x))
        correction[:, :2] -= gain
        p = correction @ p @ correction.T + gain @ r @ gain.T
        self.p = (p + p.T) / 2
