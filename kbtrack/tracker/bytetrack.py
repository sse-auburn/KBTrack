"""
ByteTrack two-stage short-term association (Algorithm 1).

Stage 1: match high-confidence detections to existing tracks via Hungarian + IoU.
Stage 2: match low-confidence detections to unmatched tracks.
Lost tracks are retained for up to `max_lost_age` frames before deletion.
"""

from __future__ import annotations

from .matching import build_cost_matrix, hungarian_match
from .track import Detection, Track, TrackState


class ByteTracker:
    def __init__(
        self,
        tau_high: float = 0.6,        # high-confidence score threshold
        tau_low: float = 0.1,          # low-confidence score threshold
        gate_high: float = 0.7,        # max cost (1-IoU+penalty) for stage-1 match
        gate_low: float = 1.0,         # max cost for stage-2 match
        label_penalty: float = 0.5,    # extra cost for class mismatch (λ in Eq. 9)
        max_lost_age: int = 30,        # frames a lost track is kept before deletion
        min_hits: int = 3,             # hits needed to confirm a track
    ) -> None:
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.gate_high = gate_high
        self.gate_low = gate_low
        self.label_penalty = label_penalty
        self.max_lost_age = max_lost_age
        self.min_hits = min_hits

        self.tracks: list[Track] = []
        self._next_id: int = 1

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def update(self, detections: list[Detection]) -> list[Track]:
        """
        Process one frame of detections.
        Returns all tracks that are not yet deleted (Tentative + Confirmed + Lost).
        """
        dets_high = [d for d in detections if d.conf >= self.tau_high]
        dets_low = [d for d in detections if self.tau_low <= d.conf < self.tau_high]

        for t in self.tracks:
            t.predict()

        active = [t for t in self.tracks if t.state != TrackState.Lost]

        # ---- Stage 1: high-confidence detections ↔ active tracks ----
        cost_h = build_cost_matrix(active, dets_high, self.label_penalty)
        matches_h, unmatched_active, unmatched_high = hungarian_match(cost_h, self.gate_high)

        for ti, di in matches_h:
            active[ti].update(dets_high[di])

        unmatched_active_tracks = [active[i] for i in unmatched_active]
        remaining_high = [dets_high[i] for i in unmatched_high]

        # ---- Stage 2: low-confidence detections ↔ unmatched active tracks ----
        cost_l = build_cost_matrix(unmatched_active_tracks, dets_low, self.label_penalty)
        matches_l, still_unmatched_active, _ = hungarian_match(cost_l, self.gate_low)

        for ti, di in matches_l:
            unmatched_active_tracks[ti].update(dets_low[di])

        # Tracks not matched in either stage → lost
        for ti in still_unmatched_active:
            unmatched_active_tracks[ti].mark_lost()

        # Recompute lost list so tracks that just became lost are eligible
        lost = [t for t in self.tracks if t.state == TrackState.Lost]

        # ---- Re-associate remaining high-conf dets with lost tracks ----
        cost_r = build_cost_matrix(lost, remaining_high, self.label_penalty)
        matches_r, _, still_new_high = hungarian_match(cost_r, self.gate_high)

        for ti, di in matches_r:
            lost[ti].update(remaining_high[di])

        # ---- Initialise new tracks for truly unmatched high-conf dets ----
        new_tracks = [
            self._new_track(remaining_high[i]) for i in still_new_high
        ]

        # ---- Prune dead tracks ----
        self.tracks = [
            t for t in self.tracks
            if not (t.state == TrackState.Lost and t.time_since_update > self.max_lost_age)
        ] + new_tracks

        return list(self.tracks)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _new_track(self, det: Detection) -> Track:
        t = Track(det, self._next_id, self.min_hits)
        self._next_id += 1
        return t

    def reassign_id(self, old_id: int, new_id: int) -> None:
        """Apply an IDSDM correction: relabel one track_id to another."""
        if old_id == new_id:
            return
        # Prevent duplicate IDs by removing any existing track with new_id
        self.tracks = [t for t in self.tracks if t.track_id != new_id]
        for t in self.tracks:
            if t.track_id == old_id:
                t.track_id = new_id
                return

    def remove_track(self, track_id: int) -> None:
        self.tracks = [t for t in self.tracks if t.track_id != track_id]

    @property
    def next_id(self) -> int:
        return self._next_id
