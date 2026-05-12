"""
CLI entry point — KBTrack ensemble training and evaluation.

Subcommands
-----------
train-cutmix    Train YOLOv11x-seg on CutMix-augmented data.
train-transfer  Three-stage cross-species sequential transfer learning.
evaluate        Evaluate individual models + ensemble on a test set.
infer           Run ensemble inference on images or video.

Examples
--------
# Train CutMix model
python train_eval_ensemble.py train-cutmix \\
    --data cutmix_dataset/data.yaml --epochs 200 --batch 16

# Train transfer model
python train_eval_ensemble.py train-transfer \\
    --ligustrum-data lig/data.yaml --azalea-data az/data.yaml --epochs 200

# Evaluate ensemble
python train_eval_ensemble.py evaluate \\
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \\
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \\
    --data dataset/data.yaml --beta 0.5

# Inference
python train_eval_ensemble.py infer \\
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \\
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \\
    --source path/to/images --out-dir ensemble_results
"""

import argparse

from kbtrack.utils import set_seed
from kbtrack.ensemble.train import train_cutmix_model, train_transfer_model
from kbtrack.ensemble.evaluate import evaluate_ensemble, run_inference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KBTrack ensemble: train, evaluate, and infer."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared training arguments
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--epochs",  type=int, default=200)
    shared.add_argument("--imgsz",   type=int, default=640)
    shared.add_argument("--batch",   type=int, default=16)
    shared.add_argument("--device",  type=str, default="0",
                        help="CUDA device id(s) e.g. '0', '0,1', or 'cpu'")
    shared.add_argument("--seed",    type=int, default=42)

    # train-cutmix
    p = sub.add_parser("train-cutmix", parents=[shared],
                       help="Train the CutMix-augmented YOLOv11x-seg model")
    p.add_argument("--data",    type=str, required=True,
                   help="YOLO data.yaml for the CutMix dataset")
    p.add_argument("--project", type=str, default="runs/cutmix")
    p.add_argument("--name",    type=str, default="yolov11x_cutmix")

    # train-transfer
    p = sub.add_parser("train-transfer", parents=[shared],
                       help="Run cross-species sequential transfer learning")
    p.add_argument("--ligustrum-data",  type=str, required=True,
                   help="data.yaml for Ligustrum 'Sunshine' only")
    p.add_argument("--azalea-data",     type=str, required=True,
                   help="data.yaml for Azalea (or combined) data")
    p.add_argument("--freeze-layers",   type=int, default=10,
                   help="Early backbone parameters to freeze in stage 2b (default: 10)")
    p.add_argument("--project", type=str, default="runs/transfer")
    p.add_argument("--name",    type=str, default="yolov11x_transfer")

    # evaluate
    p = sub.add_parser("evaluate", help="Evaluate ensemble on a test set")
    p.add_argument("--cutmix-weights",   type=str, required=True)
    p.add_argument("--transfer-weights", type=str, required=True)
    p.add_argument("--data",  type=str, required=True,
                   help="data.yaml with a 'test' split key")
    p.add_argument("--beta",  type=float, default=0.5,
                   help="Ensemble weight for CutMix model (default: 0.5)")
    p.add_argument("--imgsz", type=int,   default=640)
    p.add_argument("--conf",  type=float, default=0.25)
    p.add_argument("--iou",   type=float, default=0.45)
    p.add_argument("--device",type=str,   default="0")

    # infer
    p = sub.add_parser("infer", help="Run ensemble inference on images/video")
    p.add_argument("--cutmix-weights",   type=str, required=True)
    p.add_argument("--transfer-weights", type=str, required=True)
    p.add_argument("--source",  type=str, required=True,
                   help="Image directory, video file, or glob pattern")
    p.add_argument("--beta",    type=float, default=0.5)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--conf",    type=float, default=0.25)
    p.add_argument("--iou",     type=float, default=0.45)
    p.add_argument("--device",  type=str,   default="0")
    p.add_argument("--out-dir", type=str,   default="ensemble_results")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(getattr(args, "seed", 42))

    dispatch = {
        "train-cutmix":   train_cutmix_model,
        "train-transfer": train_transfer_model,
        "evaluate":       evaluate_ensemble,
        "infer":          run_inference,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
