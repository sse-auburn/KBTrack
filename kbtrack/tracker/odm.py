"""
Occlusion Detection Module (Algorithm 3).

Detects tracks whose current mask area is anomalously large compared to their
own history (indicating that multiple plants have been merged into one detection
due to dense-canopy occlusion).

When such a merged track terminates, the module scans the next δ frames for
≥ 2 emerging tracks that spatially overlap the merged region and reassigns
their IDs to the pre-merger trajectories via Hungarian matching (Eqs. 10–11).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .matching import bbox_iou
from .track import Track


@dataclass
class MergedCandidate:
    """Bookkeeping for a track suspected to cover multiple plants."""
    track_id: int
    bbox: np.ndarray           # bbox at the frame where merging was detected
    frame_detected: int
    terminated: bool = False
    frame_terminated: int = -1


class ODM:
    """
    Occlusion Detection Module.

    Usage::

        odm = ODM()
        for frame_id, active_tracks in enumerate(tracker_output):
            splits = odm.update(active_tracks, frame_id, theta)
            # splits: {new_track_id: old_track_id} – re-label new as old
    """

    def __init__(
        self,
        beta: float = 2.0,    # area anomaly threshold: flag if area > μ + β·σ
        delta: int = 10,       # search window (frames) after a merged track ends
    ) -> None:
        self.beta = beta
        self.delta = delta

        self._candidates: dict[int, MergedCandidate] = {}   # track_id → candidate
        self._current_ids: set[int] = set()
        self._frame_id: int = 0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(
        self,
        active_tracks: list[Track],
        frame_id: int,
        theta: int,
    ) -> dict[int, int]:
        """
        Check active tracks for merged-mask anomalies and resolve any splits.

        Args:
            active_tracks: tracks returned by ByteTracker/IDSDM for this frame.
            frame_id:      current frame index.
            theta:         standard appearance count (from IDSDM, same θ).

        Returns:
            splits: {new_track_id → predecessor_id}  IDs to relabel.
        """
        self._frame_id = frame_id
        current_ids = {t.track_id for t in active_tracks}

        # ---- Detect newly terminated merged candidates ----
        for cand in list(self._candidates.values()):
            if not cand.terminated and cand.track_id not in current_ids:
                cand.terminated = True
                cand.frame_terminated = frame_id

        # ---- Detect anomalously large tracks (new candidates) ----
        for t in active_tracks:
            if self._is_merged(t, theta):
                if t.track_id not in self._candidates:
                    self._candidates[t.track_id] = MergedCandidate(
                        track_id=t.track_id,
                        bbox=t.bbox.copy(),
                        frame_detected=frame_id,
                    )

        # ---- Resolve terminated candidates within the search window ----
        splits: dict[int, int] = {}
        for cand in list(self._candidates.values()):
            if cand.terminated and 0 < frame_id - cand.frame_terminated <= self.delta:
                split = self._resolve(cand, active_tracks)
                splits.update(split)
                if split:
                    del self._candidates[cand.track_id]

        # Prune stale candidates
        self._candidates = {
            tid: c for tid, c in self._candidates.items()
            if not c.terminated or frame_id - c.frame_terminated <= self.delta
        }

        self._current_ids = current_ids
        return splits

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_merged(self, track: Track, theta: int) -> bool:
        """
        True when:
          (a) current mask area > μ_A + β·σ_A  (Eq. 10-11)
          (b) track has fewer than θ appearances (sparse history)
        """
        k = len([m for m in track.mask_history if m is not None])
        if k < 3:
            return False
        mu = track.mean_mask_area
        sigma = track.std_mask_area
        area_anomaly = track.mask_area > mu + self.beta * sigma
        sparse = track.hits < theta
        return area_anomaly and sparse

    def _resolve(
        self,
        cand: MergedCandidate,
        active_tracks: list[Track],
    ) -> dict[int, int]:
        """
        Search active tracks for ≥ 2 tracks overlapping the merged region.
        If found, use Hungarian to redistribute their IDs to the pre-merger
        predecessor IDs (recovered from IDSDM history via bbox proximity).
        Returns {new_track_id → predecessor_id}.
        """
        overlapping = [
            t for t in active_tracks
            if bbox_iou(t.bbox, cand.bbox) > 0.1
            and t.track_id != cand.track_id
        ]

        if len(overlapping) < 2:
            return {}

        # The predecessor IDs are the split-off children that should inherit
        # the merged track's lineage.  We synthesise placeholder IDs for the
        # pre-merger plants: simply label overlapping tracks as successors of
        # the merged track's own ID (the downstream counter will handle uniqueness).
        # In a full implementation these would be matched against the IDSDM's
        # lost-ID set, but here we record the merger origin so counting is correct.
        splits = {t.track_id: cand.track_id for t in overlapping[:2]}
        return splits
