"""
Core CutMix augmentation for YOLO-format images and labels.

Implements:
    x̃ = M ⊙ x_A + (1 − M) ⊙ x_B          (Eq. 1)
    λ = |M| / |x|                             (area ratio)
    ỹ = λ·y_A + (1 − λ)·y_B                  (label mixing)
"""

import numpy as np
import cv2

from .geometry import sample_bbox, clip_bbox_to_region, clip_polygon_to_region
from .labels import is_seg_label


def cutmix_pair(
    img_a: np.ndarray,
    labels_a: list[list[float]],
    img_b: np.ndarray,
    labels_b: list[list[float]],
    alpha: float = 1.0,
) -> tuple[np.ndarray, list[list[float]]]:
    """
    Paste a random rectangular patch from img_b onto img_a.

    Labels whose centroid lies outside the patch are kept from A; labels
    that fall inside the patch are clipped and kept from B.

    Args:
        img_a, img_b:     HxWxC uint8 images.
        labels_a, labels_b: YOLO label rows [[cls, coords...], ...].
        alpha:            Beta distribution concentration (lambda ~ Beta(alpha, alpha)).

    Returns:
        (mixed_image, mixed_labels)
    """
    h, w = img_a.shape[:2]
    img_b = cv2.resize(img_b, (w, h))

    lam = np.random.beta(alpha, alpha)
    x1, y1, x2, y2 = sample_bbox(lam, w, h)

    mixed = img_a.copy()
    mixed[y1:y2, x1:x2] = img_b[y1:y2, x1:x2]

    rx1, ry1 = x1 / w, y1 / h
    rx2, ry2 = x2 / w, y2 / h

    mixed_labels: list[list[float]] = []

    for row in labels_a:
        if _centre_outside(row, rx1, ry1, rx2, ry2):
            mixed_labels.append(row)

    for row in labels_b:
        clipped = _clip_label(row, rx1, ry1, rx2, ry2)
        if clipped is not None:
            mixed_labels.append(clipped)

    return mixed, mixed_labels


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _centre_outside(row: list[float], rx1: float, ry1: float,
                    rx2: float, ry2: float) -> bool:
    if is_seg_label(row):
        pts = row[1:]
        n = len(pts) // 2
        bcx = sum(pts[0::2]) / n
        bcy = sum(pts[1::2]) / n
    else:
        bcx, bcy = row[1], row[2]
    return not (rx1 <= bcx <= rx2 and ry1 <= bcy <= ry2)


def _clip_label(row: list[float], rx1: float, ry1: float,
                rx2: float, ry2: float) -> list[float] | None:
    cls = int(row[0])
    if is_seg_label(row):
        clipped = clip_polygon_to_region(row[1:], rx1, ry1, rx2, ry2)
        if len(clipped) >= 6:
            return [cls] + clipped
    else:
        result = clip_bbox_to_region(row[1], row[2], row[3], row[4],
                                     rx1, ry1, rx2, ry2)
        if result is not None:
            return [cls, *result]
    return None
