"""
I/O helpers for loading ground-truth and prediction files.

Ground-truth format (MOT Challenge / DarkLabel export):
    frame, id, left, top, width, height, confidence, class, visibility
    All values are 1-indexed frames; coordinates are in pixels.

Tracker output format (from run_tracker.py):
    frame, track_id, class, cx, cy, w, h, state
    Frames are 0-indexed; bbox is [cx, cy, w, h].

Both are normalised internally to TrackEntry with 0-indexed frames and
bbox in [cx, cy, w, h] format.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class TrackEntry:
    frame: int
    track_id: int
    bbox: np.ndarray   # [cx, cy, w, h] pixel coords
    cls: int = 0


# ---------------------------------------------------------------------------
# Ground-truth loader (MOT format)
# ---------------------------------------------------------------------------

def load_mot_gt(
    path: Path,
    zero_indexed: bool = False,
    cls_col: int | None = 7,       # column index for class (None = ignore)
) -> dict[int, list[TrackEntry]]:
    """
    Load a MOT-format ground-truth file.

    Standard columns:
        0: frame  1: id  2: left  3: top  4: width  5: height
        6: conf   7: class  8: visibility

    By default frames are 1-indexed in MOT; set zero_indexed=True if
    your file uses 0-based frames.

    Returns {frame_id: [TrackEntry, ...]} with 0-indexed frame keys.
    """
    frames: dict[int, list[TrackEntry]] = {}

    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            cols = [c.strip() for c in row]
            frame = int(float(cols[0]))
            if not zero_indexed:
                frame -= 1   # convert to 0-indexed

            tid = int(float(cols[1]))
            left, top, w, h = (float(cols[i]) for i in (2, 3, 4, 5))
            cx = left + w / 2
            cy = top + h / 2
            cls = int(float(cols[cls_col])) if (cls_col is not None and len(cols) > cls_col) else 0

            entry = TrackEntry(
                frame=frame,
                track_id=tid,
                bbox=np.array([cx, cy, w, h], dtype=np.float32),
                cls=cls,
            )
            frames.setdefault(frame, []).append(entry)

    return frames


# ---------------------------------------------------------------------------
# Tracker prediction loader (run_tracker.py CSV)
# ---------------------------------------------------------------------------

def load_tracker_csv(path: Path) -> dict[int, list[TrackEntry]]:
    """
    Load the tracks.csv produced by run_tracker.py.

    Columns: frame, track_id, class, cx, cy, w, h, state
    Only Confirmed tracks are loaded (state == "Confirmed").
    """
    frames: dict[int, list[TrackEntry]] = {}

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("state", "Confirmed") != "Confirmed":
                continue
            frame = int(row["frame"])
            tid = int(row["track_id"])
            cx, cy, w, h = (float(row[k]) for k in ("cx", "cy", "w", "h"))
            cls = _parse_cls(row.get("class", "0"))
            entry = TrackEntry(
                frame=frame,
                track_id=tid,
                bbox=np.array([cx, cy, w, h], dtype=np.float32),
                cls=cls,
            )
            frames.setdefault(frame, []).append(entry)

    return frames


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_cls(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def all_frame_ids(
    gt: dict[int, list[TrackEntry]],
    pred: dict[int, list[TrackEntry]],
) -> list[int]:
    """Sorted union of frame IDs present in GT or predictions."""
    return sorted(set(gt) | set(pred))
