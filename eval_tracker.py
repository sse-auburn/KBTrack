"""
CLI entry point — evaluate KBTrack tracking and counting results.

Computes MOTA, MOTP, IDSW, Frag, HOTA, CIDP, MAE, RMSE as described
in Section 3.4 of the KBTrack paper.

Ground-truth files must be in MOT format (one .txt per sequence):
    frame, id, left, top, width, height, confidence, class, visibility

Prediction files come from run_tracker.py outputs:
    tracks.csv       — per-frame detections
    corrections.json — IDSDM correction log (needed for CIDP)

Usage — single sequence
-----------------------
python eval_tracker.py single \\
    --gt-file    annotations/seq1_gt.txt \\
    --pred-csv   tracker_output/seq1/tracks.csv \\
    --corrections tracker_output/seq1/corrections.json \\
    --gt-count   47

Usage — multiple sequences (batch)
-----------------------------------
python eval_tracker.py batch \\
    --gt-dir    annotations/ \\
    --pred-dir  tracker_output/ \\
    --counts    counts.csv      # CSV: sequence_name, gt_count

counts.csv format:
    seq1, 47
    seq2, 32
    ...
"""

import argparse
import csv
import json
from pathlib import Path

from kbtrack.eval.io import load_mot_gt, load_tracker_csv
from kbtrack.eval.metrics import compute_metrics, compute_metrics_multi


# ---------------------------------------------------------------------------
# Printers
# ---------------------------------------------------------------------------

_WIDTH = 52
_BORDER = "─" * _WIDTH


def _print_header(title: str) -> None:
    print(f"\n┌{_BORDER}┐")
    print(f"│{'KBTrack Evaluation: ' + title:^{_WIDTH}}│")
    print(f"└{_BORDER}┘")


def _print_metrics(metrics: dict, title: str = "") -> None:
    if title:
        print(f"\n  {title}")
        print(f"  {'─' * 44}")

    tracking_keys = ["MOTA", "MOTP", "HOTA", "IDSW", "Frag"]
    correction_keys = ["CIDP"]
    count_keys = ["MAE", "RMSE", "GT_count", "Pred_count"]

    groups = [
        ("Tracking", tracking_keys),
        ("ID Correction", correction_keys),
        ("Counting",  count_keys),
    ]
    for group_name, keys in groups:
        print(f"\n  [{group_name}]")
        for k in keys:
            if k in metrics:
                val = metrics[k]
                if isinstance(val, float):
                    print(f"    {k:<14} {val:.4f}")
                else:
                    print(f"    {k:<14} {val}")


# ---------------------------------------------------------------------------
# Single sequence
# ---------------------------------------------------------------------------

def run_single(args: argparse.Namespace) -> None:
    _print_header("Single Sequence")

    gt = load_mot_gt(
        Path(args.gt_file),
        zero_indexed=args.zero_indexed,
        cls_col=args.cls_col,
    )
    pred = load_tracker_csv(Path(args.pred_csv))

    corrections_log = []
    if args.corrections and Path(args.corrections).exists():
        with open(args.corrections) as f:
            corrections_log = json.load(f)

    # Derive pred_count from unique track IDs in pred
    pred_count = len({e.track_id for entries in pred.values() for e in entries})

    metrics = compute_metrics(
        gt=gt,
        pred=pred,
        gt_count=args.gt_count,
        pred_count=pred_count,
        corrections_log=corrections_log,
        iou_thresh=args.iou_thresh,
        cidp_window=args.cidp_window,
    )

    _print_metrics(metrics)
    print()

    if args.out:
        _save_csv([{"sequence": Path(args.gt_file).stem, **metrics}], Path(args.out))
        print(f"Results saved to {args.out}")


# ---------------------------------------------------------------------------
# Batch (multiple sequences)
# ---------------------------------------------------------------------------

def run_batch(args: argparse.Namespace) -> None:
    _print_header("Batch Evaluation")

    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)

    gt_count_map = _load_counts(Path(args.counts))

    sequences = []
    rows = []

    for gt_file in sorted(gt_dir.glob("*.txt")):
        seq_name = gt_file.stem
        seq_pred_dir = pred_dir / seq_name

        pred_csv = seq_pred_dir / "tracks.csv"
        if not pred_csv.exists():
            print(f"  [skip] {seq_name}: no tracks.csv found at {pred_csv}")
            continue

        if seq_name not in gt_count_map:
            print(f"  [skip] {seq_name}: no gt_count in {args.counts}")
            continue

        gt = load_mot_gt(gt_file, zero_indexed=args.zero_indexed, cls_col=args.cls_col)
        pred = load_tracker_csv(pred_csv)

        corrections_log = []
        corr_path = seq_pred_dir / "corrections.json"
        if corr_path.exists():
            with open(corr_path) as f:
                corrections_log = json.load(f)

        pred_count = len({e.track_id for entries in pred.values() for e in entries})

        sequences.append({
            "gt": gt,
            "pred": pred,
            "gt_count": gt_count_map[seq_name],
            "pred_count": pred_count,
            "corrections_log": corrections_log,
            "iou_thresh": args.iou_thresh,
            "cidp_window": args.cidp_window,
        })

        seq_metrics = compute_metrics(**sequences[-1])
        _print_metrics(seq_metrics, title=seq_name)
        rows.append({"sequence": seq_name, **seq_metrics})

    if not sequences:
        print("No sequences evaluated.")
        return

    print(f"\n{'─'*54}")
    agg = compute_metrics_multi(sequences)
    _print_metrics(agg, title="AGGREGATE")

    if args.out:
        rows.append({"sequence": "AGGREGATE", **agg})
        _save_csv(rows, Path(args.out))
        print(f"\nResults saved to {args.out}")

    print()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            name = row[0].strip()
            count = int(row[1].strip())
            counts[name] = count
    return counts


def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate KBTrack predictions against MOT-format ground truth."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Shared eval params
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--iou-thresh",   type=float, default=0.5,
                        help="IoU threshold for MOTA/MOTP matching (default: 0.5)")
    shared.add_argument("--cidp-window",  type=int,   default=10,
                        help="Frames to verify a correction is stable (default: 10)")
    shared.add_argument("--zero-indexed", action="store_true",
                        help="GT file uses 0-indexed frames (default: 1-indexed)")
    shared.add_argument("--cls-col",      type=int,   default=7,
                        help="Column index for class in MOT GT file (default: 7)")
    shared.add_argument("--out",          type=str,   default=None,
                        help="Optional path to save results as CSV")

    # single
    p = sub.add_parser("single", parents=[shared],
                       help="Evaluate one sequence")
    p.add_argument("--gt-file",     type=str, required=True,
                   help="MOT-format ground-truth .txt file")
    p.add_argument("--pred-csv",    type=str, required=True,
                   help="tracks.csv from run_tracker.py")
    p.add_argument("--corrections", type=str, default=None,
                   help="corrections.json from run_tracker.py (for CIDP)")
    p.add_argument("--gt-count",    type=int, required=True,
                   help="Manually recorded plant count for this sequence")

    # batch
    p = sub.add_parser("batch", parents=[shared],
                       help="Evaluate multiple sequences and aggregate")
    p.add_argument("--gt-dir",   type=str, required=True,
                   help="Directory of MOT GT .txt files (one per sequence)")
    p.add_argument("--pred-dir", type=str, required=True,
                   help="Directory of tracker output sub-folders (seq_name/tracks.csv)")
    p.add_argument("--counts",   type=str, required=True,
                   help="CSV file mapping sequence_name → gt_count")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "single":
        run_single(args)
    elif args.command == "batch":
        run_batch(args)


if __name__ == "__main__":
    main()
