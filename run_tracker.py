"""
CLI entry point — run the full KBTrack pipeline on a video or image directory.

The script feeds each frame through the ensemble detector (or a single model),
converts the detections to KBTrack Detection objects, and runs KBTracker.
The annotated output video and a per-frame CSV are written to --out-dir.

Examples
--------
# Single model
python run_tracker.py \\
    --weights runs/cutmix/yolov11x_cutmix/weights/best.pt \\
    --source  path/to/video.mp4 \\
    --out-dir tracker_output

# Ensemble (both models)
python run_tracker.py \\
    --cutmix-weights   runs/cutmix/yolov11x_cutmix/weights/best.pt \\
    --transfer-weights runs/transfer/yolov11x_transfer_stage3_intertwine/weights/best.pt \\
    --source  path/to/video.mp4 \\
    --beta 0.5 --out-dir tracker_output
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from kbtrack.ensemble.fusion import ensemble_predict
from kbtrack.tracker.kbtracker import KBTracker
from kbtrack.tracker.track import Detection, TrackState
from kbtrack.utils import set_seed

# Colour palette — 20 visually distinct colours for track IDs
_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def _colour(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[track_id % len(_PALETTE)]


# ---------------------------------------------------------------------------
# Detection conversion
# ---------------------------------------------------------------------------

def results_to_detections(
    results: list,
    img_h: int,
    img_w: int,
) -> list[Detection]:
    """Convert ultralytics Results to KBTrack Detection objects."""
    dets: list[Detection] = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue
        boxes = r.boxes
        masks_data = r.masks  # may be None for detection-only models

        for idx in range(len(boxes)):
            xyxy = boxes.xyxy[idx].cpu().numpy()
            conf = float(boxes.conf[idx].cpu())
            cls = int(boxes.cls[idx].cpu())

            cx = (xyxy[0] + xyxy[2]) / 2
            cy = (xyxy[1] + xyxy[3]) / 2
            w = xyxy[2] - xyxy[0]
            h = xyxy[3] - xyxy[1]
            bbox = np.array([cx, cy, w, h], dtype=np.float32)

            mask = None
            if masks_data is not None:
                raw = masks_data.data[idx].cpu().numpy()
                # Resize mask to original image size
                mask = cv2.resize(
                    raw.astype(np.uint8), (img_w, img_h),
                    interpolation=cv2.INTER_NEAREST,
                )

            dets.append(Detection(bbox=bbox, conf=conf, cls=cls, mask=mask))

    return dets


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def draw_tracks(frame: np.ndarray, results, class_names: dict) -> np.ndarray:
    """Draw bounding boxes, masks, and IDs onto a copy of the frame."""
    vis = frame.copy()

    for r in results:
        tid = r.track_id
        colour = _colour(tid)
        cx, cy, w, h = r.bbox
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)

        # Draw mask
        if r.mask is not None:
            overlay = vis.copy()
            overlay[r.mask > 0] = colour
            cv2.addWeighted(overlay, 0.4, vis, 0.6, 0, vis)

        # Draw bounding box
        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 2)

        # Draw label
        cls_name = class_names.get(r.cls, str(r.cls))
        label = f"ID:{tid} {cls_name}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            vis, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return vis


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    # Load model(s)
    use_ensemble = args.cutmix_weights is not None and args.transfer_weights is not None
    if use_ensemble:
        model_c = YOLO(args.cutmix_weights)
        model_t = YOLO(args.transfer_weights)
        class_names: dict = model_c.names
        print(f"Ensemble mode: beta={args.beta}")
    else:
        model = YOLO(args.weights)
        class_names = model.names
        print(f"Single model mode: {args.weights}")

    # Open source (video or image directory)
    source = Path(args.source)
    is_video = source.is_file() and source.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    frames = _open_source(source, is_video)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracker = KBTracker(
        tau_high=args.tau_high,
        tau_low=args.tau_low,
        gate_high=args.gate_high,
        gate_low=args.gate_low,
        label_penalty=args.label_penalty,
        max_lost_age=args.max_lost_age,
        min_hits=args.min_hits,
        max_queue_len=args.queue_len,
        theta_ratio=args.theta_ratio,
        alpha=args.alpha,
        odm_beta=args.odm_beta,
        odm_delta=args.odm_delta,
    )

    writer = None
    csv_path = out_dir / "tracks.csv"
    csv_rows: list[dict] = []

    t0 = time.time()

    for frame_id, frame in enumerate(frames):
        img_h, img_w = frame.shape[:2]

        # --- Detect ---
        if use_ensemble:
            yolo_results = ensemble_predict(
                model_c, model_t,
                source=frame,
                beta=args.beta,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                device=args.device,
            )
        else:
            yolo_results = model.predict(
                frame, conf=args.conf, iou=args.iou,
                imgsz=args.imgsz, device=args.device, verbose=False,
            )

        dets = results_to_detections(yolo_results, img_h, img_w)

        # --- Track ---
        track_results, running_count = tracker.update(dets, frame_id)

        # --- Visualise ---
        vis = draw_tracks(frame, track_results, class_names)
        cv2.putText(
            vis, f"Frame:{frame_id}  Count:{running_count}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2,
        )

        if writer is None and is_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(out_dir / "tracked.mp4"), fourcc, 30, (img_w, img_h)
            )
        if writer:
            writer.write(vis)
        else:
            cv2.imwrite(str(out_dir / f"frame_{frame_id:05d}.jpg"), vis)

        # --- CSV ---
        for r in track_results:
            cx, cy, w, h = r.bbox
            csv_rows.append({
                "frame": frame_id,
                "track_id": r.track_id,
                "class": class_names.get(r.cls, r.cls),
                "cx": round(float(cx), 2),
                "cy": round(float(cy), 2),
                "w": round(float(w), 2),
                "h": round(float(h), 2),
                "state": r.state.name,
            })

        if frame_id % 50 == 0:
            elapsed = time.time() - t0
            fps = (frame_id + 1) / max(elapsed, 1e-6)
            print(f"  Frame {frame_id:5d} | count={running_count:4d} | {fps:.1f} fps")

    if writer:
        writer.release()

    # Write CSV
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer_csv.writeheader()
            writer_csv.writerows(csv_rows)

    # Write corrections log (needed for CIDP evaluation)
    corrections_path = out_dir / "corrections.json"
    with open(corrections_path, "w") as f:
        json.dump(tracker.corrections_log, f, indent=2)

    print(f"\nFinal plant count: {tracker.count}")
    print(f"Results saved to:  {out_dir}")
    print(f"  tracks.csv       – per-frame tracking results")
    print(f"  corrections.json – IDSDM correction log for CIDP evaluation")


# ---------------------------------------------------------------------------
# Source loader
# ---------------------------------------------------------------------------

def _open_source(source: Path, is_video: bool):
    """Yield frames from a video file, a single image, or a sorted image directory."""
    if is_video:
        cap = cv2.VideoCapture(str(source))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        # Single image file
        if source.is_file() and source.suffix.lower() in exts:
            frame = cv2.imread(str(source))
            if frame is not None:
                yield frame
            return
        # Image directory
        for p in sorted(source.iterdir()):
            if p.suffix.lower() in exts:
                frame = cv2.imread(str(p))
                if frame is not None:
                    yield frame


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run KBTrack on a video or image directory."
    )

    # Source / output
    parser.add_argument("--source", type=str, required=True,
                        help="Video file or directory of images")
    parser.add_argument("--out-dir", type=str, default="tracker_output")

    # Model weights (single or ensemble)
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--weights", type=str,
                     help="Single model weights (non-ensemble mode)")
    parser.add_argument("--cutmix-weights", type=str, default=None)
    parser.add_argument("--transfer-weights", type=str, default=None)

    # Detection params
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--beta", type=float, default=0.5,
                        help="Ensemble fusion weight for CutMix model")

    # ByteTracker params
    parser.add_argument("--tau-high", type=float, default=0.6)
    parser.add_argument("--tau-low", type=float, default=0.1)
    parser.add_argument("--gate-high", type=float, default=0.7)
    parser.add_argument("--gate-low", type=float, default=1.0)
    parser.add_argument("--label-penalty", type=float, default=0.5)
    parser.add_argument("--max-lost-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)

    # IDSDM params
    parser.add_argument("--queue-len", type=int, default=60)
    parser.add_argument("--theta-ratio", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.3)

    # ODM params
    parser.add_argument("--odm-beta", type=float, default=2.0)
    parser.add_argument("--odm-delta", type=int, default=10)

    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    # Validate model args
    has_ensemble = args.cutmix_weights and args.transfer_weights
    has_single = args.weights is not None
    if not has_ensemble and not has_single:
        raise SystemExit(
            "Provide either --weights (single model) or "
            "both --cutmix-weights and --transfer-weights (ensemble)."
        )

    run(args)


if __name__ == "__main__":
    main()
