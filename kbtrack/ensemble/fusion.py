"""
Softmax-weighted ensemble fusion for two YOLOv11x-seg models (Eqs. 3–4).

    p_i^m  = softmax(z_i^m)                          (Eq. 3)
    p̂_i   = β·p_i^(cutmix) + (1−β)·p_i^(transfer)  (Eq. 4)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


def ensemble_predict(
    model_cutmix: YOLO,
    model_transfer: YOLO,
    source,
    beta: float = 0.5,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    device: str = "0",
) -> list:
    """
    Run both models on `source` and fuse per-detection class probabilities.

    Detections are matched between the two models via Hungarian assignment
    on IoU.  For every matched pair the class probability vectors are fused;
    unmatched detections keep their original model's confidence.

    Returns a list of ultralytics Results objects (one per input image).
    """
    results_c = model_cutmix.predict(
        source, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False
    )
    results_t = model_transfer.predict(
        source, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False
    )

    fused = []
    for rc, rt in zip(results_c, results_t):
        if (
            rc.boxes is not None and rt.boxes is not None
            and len(rc.boxes) > 0 and len(rt.boxes) > 0
        ):
            n_cls = _n_classes(rc, rt)
            p_c = _softmax_one_hot(rc.boxes.cls.long(), rc.boxes.conf, n_cls)
            p_t = _softmax_one_hot(rt.boxes.cls.long(), rt.boxes.conf, n_cls)

            # Match detections by IoU; update confidences for matched pairs
            matches = _match_boxes(rc.boxes.xyxy, rt.boxes.xyxy)
            fused_conf = rc.boxes.conf.clone()
            for i_c, i_t in matches:
                fused_prob = beta * p_c[i_c] + (1 - beta) * p_t[i_t]
                fused_conf[i_c] = fused_prob.max()
            rc.boxes.conf[:] = fused_conf

        fused.append(rc)

    return fused


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _n_classes(rc, rt) -> int:
    return max(int(rc.boxes.cls.max().item()), int(rt.boxes.cls.max().item())) + 1


def _softmax_one_hot(
    cls_ids: torch.Tensor, confs: torch.Tensor, n_cls: int
) -> torch.Tensor:
    """Build a (N, n_cls) softmax probability matrix from class ids and scores."""
    one_hot = F.one_hot(cls_ids, num_classes=n_cls).float() * confs.unsqueeze(-1)
    return F.softmax(one_hot, dim=-1)


def _bbox_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / (union + 1e-6)


def _match_boxes(boxes_c: torch.Tensor, boxes_t: torch.Tensor, iou_thresh: float = 0.1):
    """Match detections between two models via IoU using the Hungarian algorithm."""
    c = boxes_c.cpu().numpy()
    t = boxes_t.cpu().numpy()
    n_c, n_t = len(c), len(t)
    if n_c == 0 or n_t == 0:
        return []

    iou = np.zeros((n_c, n_t))
    for i in range(n_c):
        for j in range(n_t):
            iou[i, j] = _bbox_iou_xyxy(c[i], t[j])

    cost = 1.0 - iou
    row_ind, col_ind = linear_sum_assignment(cost)

    matches = []
    for r, c_idx in zip(row_ind, col_ind):
        if iou[r, c_idx] >= iou_thresh:
            matches.append((r, c_idx))
    return matches
