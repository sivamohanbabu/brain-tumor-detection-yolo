"""Patient-Level Dataset Splitting and YOLO Annotation Validation.

Prevents slice-level data leakage across train/val/test sets by grouping
MRI slices strictly by patient_id before partitioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
import random


@dataclass(frozen=True)
class SliceRecord:
    """Metadata for a single 2D MRI slice."""

    image_path: Path
    label_path: Path
    patient_id: str


def split_by_patient(
    records: Sequence[SliceRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[SliceRecord]]:
    """Split MRI slice records strictly at the patient level to prevent data leakage."""
    if not (0.0 < train_ratio < 1.0 and 0.0 <= val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0.")

    by_patient: Dict[str, List[SliceRecord]] = {}
    for rec in records:
        by_patient.setdefault(rec.patient_id, []).append(rec)

    patient_ids = sorted(by_patient.keys())
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n = len(patient_ids)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0

    train_ids = set(patient_ids[:n_train])
    val_ids = set(patient_ids[n_train : n_train + n_val])
    test_ids = set(patient_ids[n_train + n_val :])

    return {
        "train": [r for pid in train_ids for r in by_patient[pid]],
        "val": [r for pid in val_ids for r in by_patient[pid]],
        "test": [r for pid in test_ids for r in by_patient[pid]],
    }


def validate_yolo_label_lines(lines: Iterable[str], num_classes: int = 4) -> List[str]:
    """Validate YOLO annotation lines (`class xc yc w h`) and return a list of errors."""
    errors: List[str] = []
    for idx, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"Line {idx}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"Line {idx}: non-numeric token in '{line}'")
            continue

        if not (0 <= cls_id < num_classes):
            errors.append(f"Line {idx}: class_id {cls_id} out of range [0, {num_classes - 1}]")
        xc, yc, w, h = coords
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            errors.append(f"Line {idx}: normalized coords out of bounds: {coords}")
    return errors
