"""
Softmax-weighted ensemble fusion for two YOLOv11x-seg models (Eqs. 3–4).

    p_i^m  = softmax(z_i^m)                          (Eq. 3)
    p̂_i   = β·p_i^(cutmix) + (1−β)·p_i^(transfer)  (Eq. 4)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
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

    Detections are taken from `model_cutmix` (anchor); when both models
    produce the same number of detections per image, confidence scores are
    replaced by the ensemble-fused value. Otherwise the cutmix scores are
    used unchanged.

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
            and len(rc.boxes) == len(rt.boxes)
        ):
            n_cls = _n_classes(rc, rt)
            p_c = _softmax_one_hot(rc.boxes.cls.long(), rc.boxes.conf, n_cls)
            p_t = _softmax_one_hot(rt.boxes.cls.long(), rt.boxes.conf, n_cls)
            fused_conf = (beta * p_c + (1 - beta) * p_t).max(dim=-1).values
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
