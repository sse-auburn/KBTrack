"""
YOLO-format label I/O utilities (detection and segmentation).
"""

from pathlib import Path


def read_labels(path: Path) -> list[list[float]]:
    """Return label rows as lists of floats; empty list if file is missing."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().strip().splitlines():
        parts = line.strip().split()
        if parts:
            rows.append([float(p) for p in parts])
    return rows


def write_labels(path: Path, rows: list[list[float]]) -> None:
    lines = []
    for row in rows:
        cls = int(row[0])
        coords = " ".join(f"{v:.6f}" for v in row[1:])
        lines.append(f"{cls} {coords}")
    path.write_text("\n".join(lines))


def is_seg_label(row: list[float]) -> bool:
    """Segmentation labels carry polygon coords beyond the 5 bbox values."""
    return len(row) > 5
