"""
Detection and Track data structures for KBTrack.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

from .kalman import KalmanFilter


class TrackState(IntEnum):
    Tentative = 0   # not yet confirmed (too few hits)
    Confirmed = 1   # consistently detected
    Lost = 2        # missed in latest frame(s), kept for re-association


@dataclass
class Detection:
    """One segmentation detection from the ensemble model."""
    bbox: np.ndarray          # [cx, cy, w, h] in pixel coordinates
    conf: float
    cls: int
    mask: Optional[np.ndarray] = None   # binary HxW uint8 mask


class Track:
    """
    A single plant trajectory.  Holds a Kalman filter for motion prediction
    and a mask-area history for the ODM.
    """

    def __init__(self, det: Detection, track_id: int, min_hits: int = 3) -> None:
        self.track_id = track_id
        self.cls = det.cls
        self._min_hits = min_hits

        self.kf = KalmanFilter()
        self.kf.initiate(det.bbox)

        self.mask: Optional[np.ndarray] = det.mask
        self.mask_history: list[Optional[np.ndarray]] = [det.mask]

        self.state = TrackState.Tentative
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def predict(self) -> None:
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection) -> None:
        self.kf.update(det.bbox)
        self.cls = det.cls
        self.mask = det.mask
        self.mask_history.append(det.mask)
        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.Tentative and self.hits >= self._min_hits:
            self.state = TrackState.Confirmed

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def bbox(self) -> np.ndarray:
        """Current Kalman-estimated bounding box [cx, cy, w, h]."""
        return self.kf.mean[:4].copy()

    @property
    def mask_area(self) -> float:
        return float(self.mask.sum()) if self.mask is not None else 0.0

    @property
    def mean_mask_area(self) -> float:
        areas = [m.sum() for m in self.mask_history if m is not None]
        return float(np.mean(areas)) if areas else 0.0

    @property
    def std_mask_area(self) -> float:
        areas = [m.sum() for m in self.mask_history if m is not None]
        return float(np.std(areas)) if len(areas) > 1 else 0.0
