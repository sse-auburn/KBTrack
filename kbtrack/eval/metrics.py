"""
Tracking evaluation metrics for KBTrack (Section 3.4 of the paper).

Metrics
-------
MOTA   Multi-Object Tracking Accuracy       1 − (FP + FN + IDSW) / GT_total
MOTP   Multi-Object Tracking Precision      mean IoU of matched pairs
IDSW   Identity Switches                    per-GT ID changes in matched pred
Frag   Fragmentation                        trajectory re-appearances after loss
HOTA   Higher Order Tracking Accuracy       √(DetA × AssA) averaged over α
CIDP   Corrected ID Precision (Eq. 13)      TP corrections / all corrections
MAE    Mean Absolute Error (counting)
RMSE   Root Mean Square Error (counting)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .io import TrackEntry, all_frame_ids

# IoU thresholds used for HOTA (Luiten et al., 2021)
_HOTA_ALPHAS = np.round(np.arange(0.05, 0.96, 0.05), 2)


# ---------------------------------------------------------------------------
# Pairwise IoU
# ---------------------------------------------------------------------------

def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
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
    return inter / (union + 1e-9)


def _iou_matrix(gt_list: list[TrackEntry], pred_list: list[TrackEntry]) -> np.ndarray:
    iou = np.zeros((len(gt_list), len(pred_list)))
    for i, g in enumerate(gt_list):
        for j, p in enumerate(pred_list):
            iou[i, j] = _bbox_iou(g.bbox, p.bbox)
    return iou


def _match_frame(
    gt_list: list[TrackEntry],
    pred_list: list[TrackEntry],
    iou_thresh: float,
) -> list[tuple[int, int, float]]:
    """
    Hungarian matching at given IoU threshold.
    Returns [(gt_idx, pred_idx, iou), ...] for accepted matches.
    """
    if not gt_list or not pred_list:
        return []
    iou = _iou_matrix(gt_list, pred_list)
    cost = 1.0 - iou
    row_ind, col_ind = linear_sum_assignment(cost)
    matches = []
    for r, c in zip(row_ind, col_ind):
        if iou[r, c] >= iou_thresh:
            matches.append((r, c, float(iou[r, c])))
    return matches


# ---------------------------------------------------------------------------
# Core metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
    gt_count: int,
    pred_count: int,
    corrections_log: Optional[list[dict]] = None,
    iou_thresh: float = 0.5,
    cidp_window: int = 10,
) -> dict[str, float]:
    """
    Compute all tracking and counting metrics for one video sequence.

    Args:
        gt:              Ground-truth tracks, {frame_id: [TrackEntry, ...]}.
        pred:            Predicted tracks from the tracker.
        gt_count:        Manually recorded plant count for this sequence.
        pred_count:      Unique confirmed IDs from the tracker.
        corrections_log: IDSDM correction events [{frame, old_id, new_id}].
        iou_thresh:      IoU threshold for MOTA / MOTP matching (default 0.5).
        cidp_window:     Frames to verify a correction is stable (default 10).

    Returns:
        Dict with keys: MOTA, MOTP, IDSW, Frag, HOTA, CIDP, MAE, RMSE.
    """
    frames = all_frame_ids(gt, pred)

    mota_stats = _compute_mota_stats(gt, pred, frames, iou_thresh)
    hota = _compute_hota(gt, pred, frames)
    cidp = _compute_cidp(corrections_log or [], gt, pred, iou_thresh, cidp_window)
    mae, rmse = _compute_count_errors([gt_count], [pred_count])

    gt_total = sum(len(gt.get(f, [])) for f in frames)
    denom = gt_total if gt_total > 0 else 1
    mota = 1.0 - (mota_stats["fp"] + mota_stats["fn"] + mota_stats["idsw"]) / denom
    motp = mota_stats["iou_sum"] / max(mota_stats["matches"], 1)

    return {
        "MOTA":  round(mota, 4),
        "MOTP":  round(motp, 4),
        "IDSW":  mota_stats["idsw"],
        "Frag":  mota_stats["frag"],
        "HOTA":  round(hota, 4),
        "CIDP":  round(cidp, 4),
        "MAE":   round(mae, 4),
        "RMSE":  round(rmse, 4),
        # Raw counts for debugging
        "GT_count":   gt_count,
        "Pred_count": pred_count,
        "FP":  mota_stats["fp"],
        "FN":  mota_stats["fn"],
    }


def compute_metrics_multi(
    sequences: list[dict],
) -> dict[str, float]:
    """
    Aggregate metrics over multiple sequences.

    Each element of ``sequences`` must be a dict with keys:
        gt, pred, gt_count, pred_count, [corrections_log], [iou_thresh]

    Returns averaged metrics (MOTA/MOTP/HOTA/CIDP are macro-averaged;
    MAE/RMSE are computed from the full list of (gt_count, pred_count) pairs).
    """
    per_seq = [compute_metrics(**s) for s in sequences]

    avg: dict[str, float] = {}
    scalar_keys = ["MOTA", "MOTP", "IDSW", "Frag", "HOTA", "CIDP", "FP", "FN"]
    for key in scalar_keys:
        avg[key] = round(float(np.mean([s[key] for s in per_seq])), 4)

    gt_counts = [s["GT_count"] for s in per_seq]
    pred_counts = [s["Pred_count"] for s in per_seq]
    avg["MAE"], avg["RMSE"] = _compute_count_errors(gt_counts, pred_counts)

    return avg


# ---------------------------------------------------------------------------
# MOTA / MOTP / IDSW / Frag (single threshold)
# ---------------------------------------------------------------------------

def _compute_mota_stats(
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
    frames: list[int],
    iou_thresh: float,
) -> dict:
    fp = fn = idsw = frag = 0
    iou_sum = 0.0
    matches_total = 0

    last_gt_pred: dict[int, int] = {}     # gt_id → last matched pred_id
    last_seen_frame: dict[int, int] = {}  # gt_id → last frame it was matched

    for frame in frames:
        gt_list = gt.get(frame, [])
        pred_list = pred.get(frame, [])
        frame_matches = _match_frame(gt_list, pred_list, iou_thresh)

        matched_gt = {r for r, _, _ in frame_matches}
        matched_pred = {c for _, c, _ in frame_matches}

        fp += len(pred_list) - len(matched_pred)
        fn += len(gt_list) - len(matched_gt)

        for r, c, iou_val in frame_matches:
            gt_id = gt_list[r].track_id
            pred_id = pred_list[c].track_id
            iou_sum += iou_val
            matches_total += 1

            # IDSW: GT matched to a different pred than before
            if gt_id in last_gt_pred and last_gt_pred[gt_id] != pred_id:
                idsw += 1
            last_gt_pred[gt_id] = pred_id

            # Frag: GT reappears after a gap
            if gt_id in last_seen_frame and last_seen_frame[gt_id] < frame - 1:
                frag += 1
            last_seen_frame[gt_id] = frame

    return {
        "fp": fp, "fn": fn, "idsw": idsw, "frag": frag,
        "iou_sum": iou_sum, "matches": matches_total,
    }


# ---------------------------------------------------------------------------
# HOTA (Luiten et al., 2021)
# ---------------------------------------------------------------------------

def _compute_hota(
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
    frames: list[int],
) -> float:
    """
    Compute HOTA averaged over IoU thresholds {0.05, 0.10, ..., 0.95}.
    """
    hota_vals: list[float] = []

    for alpha in _HOTA_ALPHAS:
        tp = fp = fn = 0

        # (gt_id, pred_id) → frames where this pair is matched
        pair_count: dict[tuple[int, int], int] = defaultdict(int)
        # pred_id → total frames it appears as a match (to any GT)
        pred_matched: dict[int, int] = defaultdict(int)
        # gt_id → total frames it is present in GT
        gt_present: dict[int, int] = defaultdict(int)

        for frame in frames:
            gt_list = gt.get(frame, [])
            pred_list = pred.get(frame, [])

            for g in gt_list:
                gt_present[g.track_id] += 1

            frame_matches = _match_frame(gt_list, pred_list, float(alpha))
            matched_gt = {r for r, _, _ in frame_matches}
            matched_pred = {c for _, c, _ in frame_matches}

            tp += len(frame_matches)
            fp += len(pred_list) - len(matched_pred)
            fn += len(gt_list) - len(matched_gt)

            for r, c, _ in frame_matches:
                gt_id = gt_list[r].track_id
                pred_id = pred_list[c].track_id
                pair_count[(gt_id, pred_id)] += 1
                pred_matched[pred_id] += 1

        det_a = tp / (tp + fp + fn + 1e-9)

        if pair_count:
            ass_scores = []
            for (gt_id, pred_id), tpa in pair_count.items():
                fpa = pred_matched[pred_id] - tpa
                fna = gt_present[gt_id] - tpa
                ass_scores.append(tpa / (tpa + fpa + fna + 1e-9))
            ass_a = float(np.mean(ass_scores))
        else:
            ass_a = 0.0

        hota_vals.append(float(np.sqrt(det_a * ass_a)))

    return float(np.mean(hota_vals))


# ---------------------------------------------------------------------------
# CIDP (Eq. 13)
# ---------------------------------------------------------------------------

def _compute_cidp(
    corrections_log: list[dict],
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
    iou_thresh: float,
    window: int,
) -> float:
    """
    CIDP = true-positive ID corrections / all ID corrections.

    A correction (old_id → new_id at frame t) is a true positive if:
      1. new_id is matched to some GT object g at frame t.
      2. In every subsequent frame t' ∈ [t+1, t+window] where new_id appears,
         it is still matched to g (no additional switch is induced).
    """
    if not corrections_log:
        return float("nan")

    tp_corrections = 0

    for event in corrections_log:
        frame = event["frame"]
        new_id = event["new_id"]

        # Find GT matched to new_id at the correction frame
        gt_anchor = _find_gt_for_pred(new_id, frame, gt, pred, iou_thresh)
        if gt_anchor is None:
            continue   # correction can't be verified

        # Check stability over next `window` frames
        stable = True
        for f in range(frame + 1, frame + window + 1):
            if f not in pred:
                continue
            gt_at_f = _find_gt_for_pred(new_id, f, gt, pred, iou_thresh)
            if gt_at_f is not None and gt_at_f != gt_anchor:
                stable = False
                break

        if stable:
            tp_corrections += 1

    return tp_corrections / len(corrections_log)


def _find_gt_for_pred(
    pred_id: int,
    frame: int,
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
    iou_thresh: float,
) -> Optional[int]:
    """Return GT track_id matched to pred_id at this frame, or None."""
    gt_list = gt.get(frame, [])
    pred_list = pred.get(frame, [])
    if not gt_list or not pred_list:
        return None

    pred_entry = next((p for p in pred_list if p.track_id == pred_id), None)
    if pred_entry is None:
        return None

    best_iou, best_gt_id = 0.0, None
    for g in gt_list:
        iou = _bbox_iou(g.bbox, pred_entry.bbox)
        if iou >= iou_thresh and iou > best_iou:
            best_iou = iou
            best_gt_id = g.track_id

    return best_gt_id


# ---------------------------------------------------------------------------
# Count metrics
# ---------------------------------------------------------------------------

def _compute_count_errors(
    gt_counts: list[int],
    pred_counts: list[int],
) -> tuple[float, float]:
    errors = [abs(p - g) for g, p in zip(gt_counts, pred_counts)]
    sq_errors = [(p - g) ** 2 for g, p in zip(gt_counts, pred_counts)]
    mae = float(np.mean(errors)) if errors else 0.0
    rmse = float(np.sqrt(np.mean(sq_errors))) if sq_errors else 0.0
    return round(mae, 4), round(rmse, 4)
