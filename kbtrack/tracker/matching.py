"""
IoU computation and Hungarian-matching helpers.

Cost matrix follows Equation 9 from the paper:
    C_ij = (1 − IoU(B_i^t, B_j^τ)) + λ · 1[l_i^t ≠ l_j^τ]
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .track import Detection, Track


# ---------------------------------------------------------------------------
# IoU
# ---------------------------------------------------------------------------

def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU between two bboxes [cx, cy, w, h] in pixel coords."""
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / (union + 1e-6)


def mask_iou(m_a: np.ndarray | None, m_b: np.ndarray | None) -> float:
    """Pixel-wise IoU between two binary masks; falls back to 0 if either is None."""
    if m_a is None or m_b is None:
        return 0.0
    if m_a.shape != m_b.shape:
        return 0.0
    inter = float((m_a & m_b).sum())
    union = float((m_a | m_b).sum())
    return inter / (union + 1e-6)


# ---------------------------------------------------------------------------
# Cost matrix (Eq. 9)
# ---------------------------------------------------------------------------

def build_cost_matrix(
    tracks: list[Track],
    detections: list[Detection],
    label_penalty: float = 0.5,
) -> np.ndarray:
    """Return (n_tracks × n_dets) cost matrix."""
    n, m = len(tracks), len(detections)
    cost = np.full((n, m), fill_value=2.0)  # 2.0 > max possible cost of 1.5
    for i, t in enumerate(tracks):
        for j, d in enumerate(detections):
            iou = bbox_iou(t.bbox, d.bbox)
            penalty = label_penalty if t.cls != d.cls else 0.0
            cost[i, j] = (1.0 - iou) + penalty
    return cost


# ---------------------------------------------------------------------------
# Hungarian matching with IoU gate
# ---------------------------------------------------------------------------

def hungarian_match(
    cost: np.ndarray,
    gate: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """
    Apply Hungarian algorithm; discard matches where cost > gate.

    Returns:
        matches            – list of (track_idx, det_idx) pairs
        unmatched_tracks   – track indices with no valid match
        unmatched_dets     – detection indices with no valid match
    """
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))

    row_ind, col_ind = linear_sum_assignment(cost)

    unmatched_tracks = set(range(cost.shape[0]))
    unmatched_dets = set(range(cost.shape[1]))
    matches: list[tuple[int, int]] = []

    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= gate:
            matches.append((r, c))
            unmatched_tracks.discard(r)
            unmatched_dets.discard(c)

    return matches, sorted(unmatched_tracks), sorted(unmatched_dets)
