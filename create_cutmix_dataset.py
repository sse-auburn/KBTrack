"""
CLI entry point — CutMix dataset creation.

Example
-------
python create_cutmix_dataset.py \\
    --src-images dataset/images/train \\
    --src-labels dataset/labels/train \\
    --out-dir    cutmix_dataset \\
    --n-augmented 500 --alpha 1.0 --copy-originals
"""

import argparse
from pathlib import Path

from kbtrack.cutmix.builder import build_cutmix_dataset
from kbtrack.utils import set_seed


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
                        help="Sub-folder name inside images/ and labels/ (default: train)")
    parser.add_argument("--n-augmented", type=int, default=500,
                        help="Number of CutMix images to generate (default: 500)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Beta distribution alpha for lambda sampling (default: 1.0)")
    parser.add_argument("--copy-originals", action="store_true",
                        help="Also copy original images/labels to the output dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    build_cutmix_dataset(
        src_img_dir=args.src_images,
        src_lbl_dir=args.src_labels,
        out_img_dir=args.out_dir / "images" / args.split,
        out_lbl_dir=args.out_dir / "labels" / args.split,
        n_augmented=args.n_augmented,
        alpha=args.alpha,
        copy_originals=args.copy_originals,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
