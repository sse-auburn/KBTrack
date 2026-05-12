"""
Training routines for the two KBTrack backbone models.

Model 1 — CutMix:
    YOLOv11x-seg trained on CutMix-augmented data (SGD, lr=0.01, 200 epochs).

Model 2 — Transfer:
    Three-stage cross-species sequential transfer learning:
      Stage 2a  Train on Ligustrum 'Sunshine' from COCO weights.
      Stage 2b  Freeze early layers; fine-tune on Azalea.
      Stage 2c  Feature-intertwining fine-tune (α ~ U(0.3, 0.7), Eq. 2).
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

from .hooks import FeatureIntertwineHook

_COCO_WEIGHTS = "yolo11x-seg.pt"


def train_cutmix_model(args: argparse.Namespace) -> Path:
    """Train YOLOv11x-seg on the CutMix-augmented dataset."""
    print("\n=== Stage 1: Training CutMix-augmented YOLOv11x-seg ===")
    model = YOLO(_COCO_WEIGHTS)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="SGD",
        lr0=0.01,
        project=args.project,
        name=args.name,
        device=args.device,
        seed=args.seed,
        amp=True,
    )
    weights = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"CutMix model saved to: {weights}")
    return weights


def train_transfer_model(args: argparse.Namespace) -> Path:
    """Run the three-stage cross-species sequential transfer learning pipeline."""
    print("\n=== Stage 2: Cross-species sequential transfer learning ===")

    lig_weights = _stage_2a_ligustrum(args)
    az_weights = _stage_2b_azalea(args, lig_weights)
    final_weights = _stage_2c_intertwine(args, az_weights)

    print(f"Transfer model saved to: {final_weights}")
    return final_weights


# ---------------------------------------------------------------------------
# Transfer learning stages
# ---------------------------------------------------------------------------

def _stage_2a_ligustrum(args: argparse.Namespace) -> Path:
    print("\n[2a] Training on Ligustrum 'Sunshine' from COCO weights ...")
    model = YOLO(_COCO_WEIGHTS)
    model.train(
        data=args.ligustrum_data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="SGD",
        lr0=0.01,
        project=args.project,
        name=args.name + "_stage1_lig",
        device=args.device,
        seed=args.seed,
        amp=True,
    )
    return Path(args.project) / (args.name + "_stage1_lig") / "weights" / "best.pt"


def _stage_2b_azalea(args: argparse.Namespace, lig_weights: Path) -> Path:
    print("\n[2b] Fine-tuning on Azalea with early layers frozen ...")
    model = YOLO(str(lig_weights))

    for i, (_, param) in enumerate(model.model.named_parameters()):
        if i < args.freeze_layers:
            param.requires_grad = False

    model.train(
        data=args.azalea_data,
        epochs=max(args.epochs // 2, 50),
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="SGD",
        lr0=0.005,
        project=args.project,
        name=args.name + "_stage2_az",
        device=args.device,
        seed=args.seed,
        amp=True,
    )
    return Path(args.project) / (args.name + "_stage2_az") / "weights" / "best.pt"


def _stage_2c_intertwine(args: argparse.Namespace, az_weights: Path) -> Path:
    print("\n[2c] Feature intertwining fine-tune ...")
    model = YOLO(str(az_weights))

    for param in model.model.parameters():
        param.requires_grad = True

    hook = FeatureIntertwineHook()
    backbone_layers = list(model.model.model.children())
    target_idx = min(6, len(backbone_layers) - 1) if backbone_layers else -1
    if target_idx >= 0:
        hook.register(backbone_layers[target_idx])

    model.train(
        data=args.azalea_data,
        epochs=max(args.epochs // 4, 25),
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="SGD",
        lr0=0.001,
        project=args.project,
        name=args.name + "_stage3_intertwine",
        device=args.device,
        seed=args.seed,
        amp=True,
    )
    hook.remove()

    return (
        Path(args.project)
        / (args.name + "_stage3_intertwine")
        / "weights"
        / "best.pt"
    )
