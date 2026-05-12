"""
Builds a CutMix-augmented YOLO-format dataset on disk.
"""

import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from .augment import cutmix_pair
from .labels import read_labels, write_labels

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_cutmix_dataset(
    src_img_dir: Path,
    src_lbl_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    n_augmented: int = 500,
    alpha: float = 1.0,
    copy_originals: bool = False,
    seed: int = 42,
) -> None:
    """
    Generate `n_augmented` CutMix images from `src_img_dir` and write them
    together with their mixed YOLO labels to `out_img_dir` / `out_lbl_dir`.

    Args:
        src_img_dir:    Directory of source images.
        src_lbl_dir:    Directory of corresponding YOLO label .txt files.
        out_img_dir:    Output image directory (created if absent).
        out_lbl_dir:    Output label directory (created if absent).
        n_augmented:    Number of CutMix pairs to generate.
        alpha:          Beta distribution concentration for lambda sampling.
        copy_originals: When True, also copy source images/labels to output.
        seed:           Random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in src_img_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if len(image_paths) < 2:
        raise ValueError(
            f"Need at least 2 images in {src_img_dir}, found {len(image_paths)}"
        )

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

    print(f"Done. Dataset written to {out_img_dir.parent.parent}")
