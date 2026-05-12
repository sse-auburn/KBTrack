"""
Spatial helpers for CutMix: cut-region sampling and label clipping.
"""

import random

import numpy as np


def sample_bbox(lam: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) of a random cut region with area ratio ≈ 1-lam."""
    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = max(int(img_w * cut_ratio), 1)
    cut_h = max(int(img_h * cut_ratio), 1)
    cx = random.randint(0, img_w)
    cy = random.randint(0, img_h)
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, img_w)
    y2 = min(cy + cut_h // 2, img_h)
    return x1, y1, x2, y2


def clip_bbox_to_region(
    cx: float, cy: float, w: float, h: float,
    rx1: float, ry1: float, rx2: float, ry2: float,
) -> tuple[float, float, float, float] | None:
    """
    Clip a normalised YOLO bbox (cx, cy, w, h) to a normalised rectangle.
    Returns the clipped (cx, cy, w, h), or None if there is no overlap.
    """
    bx1, by1 = cx - w / 2, cy - h / 2
    bx2, by2 = cx + w / 2, cy + h / 2

    ix1 = max(bx1, rx1)
    iy1 = max(by1, ry1)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)

    if ix2 <= ix1 or iy2 <= iy1:
        return None

    return (ix1 + ix2) / 2, (iy1 + iy2) / 2, ix2 - ix1, iy2 - iy1


def clip_polygon_to_region(
    points: list[float],
    rx1: float, ry1: float,
    rx2: float, ry2: float,
) -> list[float]:
    """
    Clip a flat normalised polygon [x, y, x, y, ...] to a rectangle using
    Sutherland-Hodgman. Returns an empty list when the polygon is fully outside.
    """
    poly = [(points[i], points[i + 1]) for i in range(0, len(points), 2)]

    def _clip_edge(poly, ex1, ey1, ex2, ey2):
        out = []
        if not poly:
            return out
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            p_in = (ex2 - ex1) * (p[1] - ey1) - (ey2 - ey1) * (p[0] - ex1) >= 0
            q_in = (ex2 - ex1) * (q[1] - ey1) - (ey2 - ey1) * (q[0] - ex1) >= 0
            if p_in:
                out.append(p)
            if p_in != q_in:
                dx, dy = ex2 - ex1, ey2 - ey1
                dpx, dpy = q[0] - p[0], q[1] - p[1]
                denom = dx * dpy - dy * dpx
                if denom != 0:
                    t = ((ex1 - p[0]) * dpy - (ey1 - p[1]) * dpx) / denom
                    out.append((p[0] + t * dx, p[1] + t * dy))
        return out

    poly = _clip_edge(poly, rx1, ry1, rx2, ry1)  # top
    poly = _clip_edge(poly, rx2, ry1, rx2, ry2)  # right
    poly = _clip_edge(poly, rx2, ry2, rx1, ry2)  # bottom
    poly = _clip_edge(poly, rx1, ry2, rx1, ry1)  # left

    flat: list[float] = []
    for pt in poly:
        flat.extend(pt)
    return flat
