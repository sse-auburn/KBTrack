"""
CutMix augmentation dataset creation for KBTrack.

Generates a CutMix-augmented YOLO-format dataset by randomly overlaying
rectangular patches between Azalea and Ligustrum 'Sunshine' images,
blending labels proportionally: y_tilde = lambda * y_A + (1 - lambda) * y_B.

Expected input layout (YOLO format):
    dataset/
        images/
            train/  *.jpg / *.png
        labels/
            train/  *.txt  (one line per instance: class cx cy w h [mask pts...])

Output is written to:
    cutmix_dataset/
        images/train/
        labels/train/
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def sample_bbox(lam: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) of a random cut region with area ratio ≈ lam."""
    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = int(img_w * cut_ratio)
    cut_h = int(img_h * cut_ratio)
    cx = random.randint(0, img_w)
    cy = random.randint(0, img_h)
    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, img_w)
    y2 = min(cy + cut_h // 2, img_h)
    return x1, y1, x2, y2


def clip_bbox_to_region(cx: float, cy: float, w: float, h: float,
                        rx1: float, ry1: float, rx2: float, ry2: float
                        ) -> tuple[float, float, float, float] | None:
    """
    Clip a YOLO bounding box (normalised cx,cy,w,h) to a rectangular region
    (normalised coords). Returns (cx, cy, w, h) of the clipped box, or None
    if the box does not overlap the region.
    """
    bx1 = cx - w / 2
    by1 = cy - h / 2
    bx2 = cx + w / 2
    by2 = cy + h / 2

    ix1 = max(bx1, rx1)
    iy1 = max(by1, ry1)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)

    if ix2 <= ix1 or iy2 <= iy1:
        return None

    ncx = (ix1 + ix2) / 2
    ncy = (iy1 + iy2) / 2
    nw = ix2 - ix1
    nh = iy2 - iy1
    return ncx, ncy, nw, nh


def clip_polygon_to_region(points: list[float],
                           rx1: float, ry1: float,
                           rx2: float, ry2: float) -> list[float]:
    """
    Clip a flat list of normalised [x, y, x, y, ...] polygon points to a
    rectangle using Sutherland-Hodgman clipping.
    Returns an empty list when the polygon is fully outside.
    """
    poly = [(points[i], points[i + 1]) for i in range(0, len(points), 2)]

    def clip_edge(poly, ex1, ey1, ex2, ey2):
        output = []
        if not poly:
            return output
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            p_in = (ex2 - ex1) * (p[1] - ey1) - (ey2 - ey1) * (p[0] - ex1) >= 0
            q_in = (ex2 - ex1) * (q[1] - ey1) - (ey2 - ey1) * (q[0] - ex1) >= 0
            if p_in:
                output.append(p)
            if p_in != q_in:
                dx, dy = ex2 - ex1, ey2 - ey1
                dpx, dpy = q[0] - p[0], q[1] - p[1]
                denom = dx * dpy - dy * dpx
                if denom != 0:
                    t = ((ex1 - p[0]) * dpy - (ey1 - p[1]) * dpx) / denom
                    output.append((p[0] + t * dx, p[1] + t * dy))
        return output

    poly = clip_edge(poly, rx1, ry1, rx2, ry1)  # top
    poly = clip_edge(poly, rx2, ry1, rx2, ry2)  # right
    poly = clip_edge(poly, rx2, ry2, rx1, ry2)  # bottom
    poly = clip_edge(poly, rx1, ry2, rx1, ry1)  # left

    flat = []
    for pt in poly:
        flat.extend([pt[0], pt[1]])
    return flat


# ---------------------------------------------------------------------------
# YOLO label I/O
# ---------------------------------------------------------------------------

def read_labels(path: Path) -> list[list[float]]:
    """Return list of label rows (class_id followed by float coords)."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().strip().splitlines():
        parts = line.strip().split()
        if parts:
            rows.append([float(p) for p in parts])
    return rows


def is_seg_label(row: list[float]) -> bool:
    """YOLO seg labels have >5 values (class + >= 8 polygon coords)."""
    return len(row) > 5


def write_labels(path: Path, rows: list[list[float]]) -> None:
    lines = []
    for row in rows:
        cls = int(row[0])
        coords = " ".join(f"{v:.6f}" for v in row[1:])
        lines.append(f"{cls} {coords}")
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Core CutMix logic
# ---------------------------------------------------------------------------

def cutmix_pair(img_a: np.ndarray, labels_a: list[list[float]],
                img_b: np.ndarray, labels_b: list[list[float]],
                alpha: float = 1.0) -> tuple[np.ndarray, list[list[float]]]:
    """
    Apply CutMix: paste a rectangular patch from img_b onto img_a.

    x_tilde = M (x) x_A + (1 - M) (x) x_B
    lambda   = |M| / |x|   (ratio of patch area kept from A)
    Labels from A outside the patch and labels from B inside the patch
    are both retained, clipped to their respective visible regions.
    """
    h, w = img_a.shape[:2]
    img_b_resized = cv2.resize(img_b, (w, h))

    lam = np.random.beta(alpha, alpha)
    x1, y1, x2, y2 = sample_bbox(lam, w, h)

    mixed = img_a.copy()
    mixed[y1:y2, x1:x2] = img_b_resized[y1:y2, x1:x2]

    # Normalised cut region (the B patch pasted onto A)
    rx1, ry1 = x1 / w, y1 / h
    rx2, ry2 = x2 / w, y2 / h

    mixed_labels: list[list[float]] = []

    # Keep A-labels whose centre lies outside the cut patch
    for row in labels_a:
        cls = int(row[0])
        if is_seg_label(row):
            pts = row[1:]
            bcx = sum(pts[0::2]) / (len(pts) // 2)
            bcy = sum(pts[1::2]) / (len(pts) // 2)
            if not (rx1 <= bcx <= rx2 and ry1 <= bcy <= ry2):
                mixed_labels.append(row)
        else:
            cx, cy = row[1], row[2]
            if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                mixed_labels.append(row)

    # Add B-labels clipped to the cut patch region
    for row in labels_b:
        cls = int(row[0])
        if is_seg_label(row):
            pts = row[1:]
            clipped = clip_polygon_to_region(pts, rx1, ry1, rx2, ry2)
            if len(clipped) >= 6:
                mixed_labels.append([cls] + clipped)
        else:
            cx, cy, bw, bh = row[1], row[2], row[3], row[4]
            clipped = clip_bbox_to_region(cx, cy, bw, bh, rx1, ry1, rx2, ry2)
            if clipped:
                mixed_labels.append([cls, *clipped])

    return mixed, mixed_labels


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def build_cutmix_dataset(
    src_img_dir: Path,
    src_lbl_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    n_augmented: int,
    alpha: float,
    copy_originals: bool,
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in src_img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if len(image_paths) < 2:
        raise ValueError(f"Need at least 2 images in {src_img_dir}, found {len(image_paths)}")

    print(f"Found {len(image_paths)} source images.")

    if copy_originals:
        for img_p in image_paths:
            shutil.copy2(img_p, out_img_dir / img_p.name)
            lbl_p = src_lbl_dir / img_p.with_suffix(".txt").name
            if lbl_p.exists():
                shutil.copy2(lbl_p, out_lbl_dir / lbl_p.name)
        print(f"Copied {len(image_paths)} original images.")

    for i in range(n_augmented):
        path_a, path_b = random.sample(image_paths, 2)

        img_a = cv2.imread(str(path_a))
        img_b = cv2.imread(str(path_b))
        if img_a is None or img_b is None:
            continue

        labels_a = read_labels(src_lbl_dir / path_a.with_suffix(".txt").name)
        labels_b = read_labels(src_lbl_dir / path_b.with_suffix(".txt").name)

        mixed_img, mixed_labels = cutmix_pair(img_a, labels_a, img_b, labels_b, alpha)

        stem = f"cutmix_{i:05d}_{path_a.stem}_x_{path_b.stem}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), mixed_img)
        write_labels(out_lbl_dir / f"{stem}.txt", mixed_labels)

        if (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/{n_augmented} CutMix images ...")

    print(f"Done. CutMix dataset written to {out_img_dir.parent.parent}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a CutMix-augmented YOLO-format dataset (det + seg)."
    )
    parser.add_argument("--src-images", type=Path, required=True,
                        help="Source images directory (e.g. dataset/images/train)")
    parser.add_argument("--src-labels", type=Path, required=True,
                        help="Source labels directory (e.g. dataset/labels/train)")
    parser.add_argument("--out-dir", type=Path, default=Path("cutmix_dataset"),
                        help="Output root directory (default: cutmix_dataset/)")
    parser.add_argument("--split", type=str, default="train",
                        help="Split name appended to out-dir sub-folders (default: train)")
    parser.add_argument("--n-augmented", type=int, default=500,
                        help="Number of CutMix images to generate (default: 500)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Beta distribution alpha for lambda sampling (default: 1.0)")
    parser.add_argument("--copy-originals", action="store_true",
                        help="Also copy original images/labels to the output dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_img_dir = args.out_dir / "images" / args.split
    out_lbl_dir = args.out_dir / "labels" / args.split

    build_cutmix_dataset(
        src_img_dir=args.src_images,
        src_lbl_dir=args.src_labels,
        out_img_dir=out_img_dir,
        out_lbl_dir=out_lbl_dir,
        n_augmented=args.n_augmented,
        alpha=args.alpha,
        copy_originals=args.copy_originals,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
