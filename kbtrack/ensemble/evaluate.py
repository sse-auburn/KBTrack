"""
Evaluation and inference for the KBTrack ensemble.
"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

from .fusion import ensemble_predict


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_ensemble(args: argparse.Namespace) -> None:
    """
    Evaluate both component models individually, then run fused ensemble
    inference on the test split and report per-class detection counts.
    """
    print("\n=== Evaluating Ensemble Model ===")

    model_cutmix = YOLO(args.cutmix_weights)
    model_transfer = YOLO(args.transfer_weights)

    print("\n[Individual] CutMix model metrics:")
    metrics_c = model_cutmix.val(
        data=args.data, imgsz=args.imgsz, conf=args.conf,
        iou=args.iou, device=args.device, split="test",
    )
    _print_metrics(metrics_c, "CutMix")

    print("\n[Individual] Transfer model metrics:")
    metrics_t = model_transfer.val(
        data=args.data, imgsz=args.imgsz, conf=args.conf,
        iou=args.iou, device=args.device, split="test",
    )
    _print_metrics(metrics_t, "Transfer")

    print("\n[Ensemble] Running fused inference on test set ...")
    test_imgs = _resolve_test_dir(args.data)
    if test_imgs is None or not test_imgs.exists():
        print("Test image directory not found. Skipping ensemble inference.")
        return

    results = ensemble_predict(
        model_cutmix, model_transfer,
        source=str(test_imgs),
        beta=args.beta,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )

    _report_class_counts(results, model_cutmix.names)

    print(
        "\nNote: aggregate mAP for the ensemble requires a custom evaluator "
        "because ultralytics .val() runs a single model. Per-model metrics "
        "above serve as individual baselines (paper reports mAP@50 = 0.982)."
    )


def _print_metrics(metrics, label: str) -> None:
    print(
        f"  {label} -> "
        f"P={metrics.box.mp:.3f}  "
        f"R={metrics.box.mr:.3f}  "
        f"mAP@50={metrics.box.map50:.3f}  "
        f"mAP@50-95={metrics.box.map:.3f}"
    )
    if hasattr(metrics, "seg") and metrics.seg is not None:
        print(
            f"  {label} seg -> "
            f"mAP@50={metrics.seg.map50:.3f}  "
            f"mAP@50-95={metrics.seg.map:.3f}"
        )


def _resolve_test_dir(data_yaml: str) -> Path | None:
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("path", "."))
    test_key = cfg.get("test", "images/test")
    return root / test_key


def _report_class_counts(results: list, class_names: dict) -> None:
    counts: dict[str, int] = {n: 0 for n in class_names.values()}
    for r in results:
        if r.boxes is not None:
            for cls_id in r.boxes.cls.int().tolist():
                counts[class_names[cls_id]] += 1
    print("\nEnsemble detection counts per class (test set):")
    for name, count in counts.items():
        print(f"  {name}: {count}")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(args: argparse.Namespace) -> None:
    """Run ensemble inference on an image directory, video, or glob pattern."""
    print("\n=== Ensemble Inference ===")
    model_cutmix = YOLO(args.cutmix_weights)
    model_transfer = YOLO(args.transfer_weights)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = ensemble_predict(
        model_cutmix, model_transfer,
        source=args.source,
        beta=args.beta,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )

    for i, r in enumerate(results):
        r.save(filename=str(out_dir / f"result_{i:05d}.jpg"))

    print(f"Saved {len(results)} result images to {out_dir}")
