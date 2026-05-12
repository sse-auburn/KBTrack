"""
KBTracker — full temporal identity inference pipeline.

Integrates three modules:
  1. ByteTracker  – short-term frame-to-frame association (Algorithm 1)
  2. IDSDM        – identity-switch detection and correction (Algorithm 2)
  3. ODM          – occlusion / merged-mask correction (Algorithm 3)

Counting strategy: unique IDs (Section 3.3 of the paper).
  Final plant count = number of distinct track IDs confirmed across the video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bytetrack import ByteTracker
from .idsdm import IDSDM
from .odm import ODM
from .track import Detection, Track, TrackState


@dataclass
class TrackResult:
    """Output for a single tracked plant in one frame."""
    track_id: int
    bbox: np.ndarray       # [cx, cy, w, h] pixels
    cls: int
    conf: float
    mask: np.ndarray | None
    state: TrackState


class KBTracker:
    """
    Full KBTrack pipeline.

    Example::

        tracker = KBTracker()
        for frame_id, detections in enumerate(det_stream):
            results, count = tracker.update(detections, frame_id)
            # results: list[TrackResult] for this frame
            # count:   unique plant IDs seen so far
    """

    def __init__(
        self,
        # ByteTracker params
        tau_high: float = 0.6,
        tau_low: float = 0.1,
        gate_high: float = 0.7,
        gate_low: float = 1.0,
        label_penalty: float = 0.5,
        max_lost_age: int = 30,
        min_hits: int = 3,
        # IDSDM params
        max_queue_len: int = 60,
        theta_ratio: float = 0.5,
        alpha: float = 0.3,
        correction_gate: float = 1.3,
        # ODM params
        odm_beta: float = 2.0,
        odm_delta: int = 10,
    ) -> None:
        self._byte_kwargs = {
            "tau_high": tau_high,
            "tau_low": tau_low,
            "gate_high": gate_high,
            "gate_low": gate_low,
            "label_penalty": label_penalty,
            "max_lost_age": max_lost_age,
            "min_hits": min_hits,
        }
        self._idsdm_kwargs = {
            "max_queue_len": max_queue_len,
            "theta_ratio": theta_ratio,
            "alpha": alpha,
            "label_penalty": label_penalty,
            "correction_gate": correction_gate,
        }
        self._odm_kwargs = {"beta": odm_beta, "delta": odm_delta}

        self._byte = ByteTracker(**self._byte_kwargs)
        self._idsdm = IDSDM(**self._idsdm_kwargs)
        self._odm = ODM(**self._odm_kwargs)

        self._theta_ratio = theta_ratio
        self._seen_ids: set[int] = set()    # all confirmed IDs → final count
        self._id_corrections: dict[int, int] = {}   # cumulative remapping
        self.corrections_log: list[dict] = []        # [{frame, old_id, new_id}] for CIDP

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        detections: list[Detection],
        frame_id: int = 0,
    ) -> tuple[list[TrackResult], int]:
        """
        Process one frame.

        Returns:
            results  – per-track output for this frame
            count    – number of unique plants confirmed so far
        """
        # Step 1: ByteTrack short-term association
        tracks = self._byte.update(detections)

        # Step 2: IDSDM identity-switch correction
        active = [t for t in tracks if t.state != TrackState.Lost]
        corrections = self._idsdm.update(active, frame_id)
        self._apply_corrections(corrections, frame_id)
        tracks = self._byte.tracks   # re-read after mutations

        # Step 3: ODM merged-mask correction
        theta = max(1, int(self._theta_ratio * len(self._idsdm.queue)))
        active = [t for t in tracks if t.state != TrackState.Lost]
        splits = self._odm.update(active, frame_id, theta)
        self._apply_splits(splits)
        tracks = self._byte.tracks

        # Step 4: Register confirmed IDs for counting
        for t in tracks:
            if t.state == TrackState.Confirmed:
                self._seen_ids.add(t.track_id)

        results = self._to_results(tracks)
        return results, len(self._seen_ids)

    @property
    def count(self) -> int:
        """Number of unique plant IDs confirmed so far."""
        return len(self._seen_ids)

    def reset(self) -> None:
        self._byte = ByteTracker(**self._byte_kwargs)
        self._idsdm = IDSDM(**self._idsdm_kwargs)
        self._odm = ODM(**self._odm_kwargs)
        self._seen_ids.clear()
        self._id_corrections.clear()
        self.corrections_log.clear()

    # ------------------------------------------------------------------
    # Correction application
    # ------------------------------------------------------------------

    def _apply_corrections(self, corrections: dict[int, int], frame_id: int = 0) -> None:
        """
        Apply IDSDM ID corrections.
        When track A is relabelled as track B:
          - Track B gets the identity; track A is removed.
          - If B was previously in _seen_ids, the correction is valid (recovery).
          - The reassigned ID is recorded so count is not inflated.
        """
        for old_id, new_id in corrections.items():
            self._byte.reassign_id(old_id, new_id)
            self._seen_ids.discard(old_id)
            self._id_corrections[old_id] = new_id
            self.corrections_log.append({"frame": frame_id, "old_id": old_id, "new_id": new_id})

    def _apply_splits(self, splits: dict[int, int]) -> None:
        """
        Apply ODM split relabelling: new emerging tracks are associated
        back to their merged predecessor so they don't inflate the count.
        {new_track_id → predecessor_track_id}
        """
        for new_id, pred_id in splits.items():
            self._byte.reassign_id(new_id, pred_id)
            self._seen_ids.discard(new_id)

    # ------------------------------------------------------------------
    # Output formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _to_results(tracks: list[Track]) -> list[TrackResult]:
        return [
            TrackResult(
                track_id=t.track_id,
                bbox=t.bbox,
                cls=t.cls,
                conf=1.0,           # conf not stored per-track; set to 1 for display
                mask=t.mask,
                state=t.state,
            )
            for t in tracks
            if t.state != TrackState.Lost
        ]
