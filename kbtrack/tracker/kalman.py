"""
Constant-velocity Kalman filter for bounding-box tracking.

State  : [cx, cy, w, h, vcx, vcy, vw, vh]
Measure: [cx, cy, w, h]
"""

import numpy as np


class KalmanFilter:
    _ndim = 4
    _dt = 1.0

    def __init__(self) -> None:
        n = self._ndim

        # Transition matrix  F
        self.F = np.eye(2 * n)
        for i in range(n):
            self.F[i, n + i] = self._dt

        # Measurement matrix  H
        self.H = np.eye(n, 2 * n)

        # Noise scale factors (tuned to typical bounding-box magnitudes)
        self._std_pos = 1.0 / 20
        self._std_vel = 1.0 / 160

        self.mean = np.zeros(2 * n)
        self.cov = np.eye(2 * n)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initiate(self, bbox: np.ndarray) -> None:
        """Initialise state from first detection [cx, cy, w, h]."""
        w, h = bbox[2], bbox[3]
        self.mean = np.r_[bbox.copy(), np.zeros(self._ndim)]
        std = np.array([
            2 * self._std_pos * w,
            2 * self._std_pos * h,
            2 * self._std_pos * w,
            2 * self._std_pos * h,
            10 * self._std_vel * w,
            10 * self._std_vel * h,
            10 * self._std_vel * w,
            10 * self._std_vel * h,
        ])
        self.cov = np.diag(std ** 2)

    def predict(self) -> None:
        """Propagate state by one time step."""
        w, h = self.mean[2], self.mean[3]
        std = np.array([
            self._std_pos * w, self._std_pos * h,
            self._std_pos * w, self._std_pos * h,
            self._std_vel * w, self._std_vel * h,
            self._std_vel * w, self._std_vel * h,
        ])
        Q = np.diag(std ** 2)
        self.mean = self.F @ self.mean
        self.cov = self.F @ self.cov @ self.F.T + Q

    def update(self, bbox: np.ndarray) -> None:
        """Correct state with new measurement [cx, cy, w, h]."""
        w, h = self.mean[2], self.mean[3]
        std = np.array([
            self._std_pos * w, self._std_pos * h,
            self._std_pos * w, self._std_pos * h,
        ])
        R = np.diag(std ** 2)
        S = self.H @ self.cov @ self.H.T + R
        K = self.cov @ self.H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (bbox - self.H @ self.mean)
        self.cov = (np.eye(2 * self._ndim) - K @ self.H) @ self.cov
