"""
Identity Switch Detection Module (Algorithm 2).

Maintains a rolling queue of the n most recent frames.  For every unique
track ID that appears in the queue it computes:

    Appear(x) = { i | x ∈ D_{t-i},  i ∈ [0, n-1] }   (Eq. 6)
        i = 0  →  current frame
        i = n-1  →  oldest frame in the queue

Classification rules (following the textual description):
    Consistent : |Appear(x)| ≥ θ
    Lost       : most recent appearance is in the old portion of the queue
                 → min(Appear(x)) > (1-α)n
    New        : only appeared in the recent portion
                 → max(Appear(x)) < (1-α)n
    Ambiguous  : appears in both portions but |Appear(x)| < θ
                 → trajectory fragmentation or identity switch

For ambiguous IDs the module builds a restricted cost matrix (Eq. 9) against
all consistently-tracked reference trajectories and applies Hungarian to
find a lower-cost reassignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .matching import bbox_iou
from .track import Track


@dataclass
class FrameRecord:
    """Snapshot of one frame: track_id → (bbox, cls, mask)."""
    frame_id: int
    entries: dict[int, tuple[np.ndarray, int, Optional[np.ndarray]]] = field(
        default_factory=dict
    )


class IDSDM:
    """
    Identity Switch Detection Module.

    Call ``update(active_tracks, frame_id)`` once per frame.
    Returns a dict ``{old_id: new_id}`` of corrections to apply.
    """

    def __init__(
        self,
        max_queue_len: int = 60,   # hard cap on queue length
        theta_ratio: float = 0.5,  # fraction of queue that counts as "consistent"
        alpha: float = 0.3,        # size of early/late temporal regions
        label_penalty: float = 0.5,
        correction_gate: float = 1.3,  # max cost for a correction to be accepted
    ) -> None:
        self.max_queue_len = max_queue_len
        self.theta_ratio = theta_ratio
        self.alpha = alpha
        self.label_penalty = label_penalty
        self.correction_gate = correction_gate

        self.queue: list[FrameRecord] = []

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(
        self,
        active_tracks: list[Track],
        frame_id: int,
    ) -> dict[int, int]:
        """
        Ingest current frame, return {old_id → corrected_id} corrections.
        """
        record = FrameRecord(
            frame_id=frame_id,
            entries={
                t.track_id: (t.bbox.copy(), t.cls, t.mask)
                for t in active_tracks
            },
        )
        self.queue.append(record)

        # Dynamic n: age of the oldest active track, capped at max_queue_len
        n = self._compute_n(active_tracks)
        if len(self.queue) > n:
            self.queue = self.queue[-n:]

        if len(self.queue) < 3:
            return {}

        n = len(self.queue)
        theta = max(1, int(self.theta_ratio * n))
        boundary = (1.0 - self.alpha) * n

        appearances = self._compute_appearances()
        consistent_ids, ambiguous_ids = self._classify(appearances, theta, boundary)

        return self._correct_switches(ambiguous_ids, consistent_ids, active_tracks, appearances)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_n(self, active_tracks: list[Track]) -> int:
        if not active_tracks:
            return self.max_queue_len
        oldest_age = max(t.age for t in active_tracks)
        return min(oldest_age, self.max_queue_len)

    def _compute_appearances(self) -> dict[int, list[int]]:
        """
        Build Appear(x) for every track ID in the queue.
        Index i=0 is the most recent frame; i=n-1 is the oldest.
        """
        n = len(self.queue)
        appearances: dict[int, list[int]] = {}
        for i, record in enumerate(reversed(self.queue)):
            for tid in record.entries:
                appearances.setdefault(tid, []).append(i)
        return appearances

    def _classify(
        self,
        appearances: dict[int, list[int]],
        theta: int,
        boundary: float,
    ) -> tuple[set[int], set[int]]:
        """
        Returns (consistent_ids, ambiguous_ids).
        Lost / New IDs are a subset of ambiguous and handled the same way.
        """
        consistent: set[int] = set()
        ambiguous: set[int] = set()

        for tid, indices in appearances.items():
            if len(indices) >= theta:
                consistent.add(tid)
            else:
                ambiguous.add(tid)

        return consistent, ambiguous

    def _correct_switches(
        self,
        ambiguous_ids: set[int],
        consistent_ids: set[int],
        active_tracks: list[Track],
        appearances: dict[int, list[int]],
    ) -> dict[int, int]:
        """
        Build a restricted cost matrix between ambiguous current-frame tracks
        and consistently-tracked reference trajectories; apply Hungarian and
        return corrections with lower cost than the original assignment.
        """
        if not ambiguous_ids or not consistent_ids:
            return {}

        amb_tracks = [t for t in active_tracks if t.track_id in ambiguous_ids]
        if not amb_tracks:
            return {}

        ref_ids = sorted(consistent_ids)

        n_a, n_r = len(amb_tracks), len(ref_ids)
        cost = np.full((n_a, n_r), fill_value=2.0)

        for i, t in enumerate(amb_tracks):
            for j, rid in enumerate(ref_ids):
                ref_bbox = self._last_bbox(rid)
                ref_cls = self._last_cls(rid)
                if ref_bbox is None:
                    continue
                iou = bbox_iou(t.bbox, ref_bbox)
                penalty = self.label_penalty if (ref_cls is not None and t.cls != ref_cls) else 0.0
                cost[i, j] = (1.0 - iou) + penalty

        row_ind, col_ind = linear_sum_assignment(cost)

        corrections: dict[int, int] = {}
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < self.correction_gate:
                old_id = amb_tracks[r].track_id
                new_id = ref_ids[c]
                if old_id != new_id:
                    corrections[old_id] = new_id

        return corrections

    def _last_bbox(self, track_id: int) -> Optional[np.ndarray]:
        for record in reversed(self.queue):
            if track_id in record.entries:
                return record.entries[track_id][0]
        return None

    def _last_cls(self, track_id: int) -> Optional[int]:
        for record in reversed(self.queue):
            if track_id in record.entries:
                return record.entries[track_id][1]
        return None
