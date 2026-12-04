"""Model Evaluation & Clinical Detection Metrics for Brain Tumor YOLO."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict


def compute_clinical_summary(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute Precision, Recall (Sensitivity), and F1-Score from detection counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_weights(weights: Path, data_yaml: Path, split: str = "test") -> None:
    """Evaluate a trained YOLO model on val/test MRI split and print mAP metrics."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split=split)
    print(f"mAP@0.50:      {metrics.box.map50:.4f}")
    print(f"mAP@0.50:0.95: {metrics.box.map:.4f}")
    print(f"Precision:     {metrics.box.mp:.4f}")
    print(f"Recall:        {metrics.box.mr:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Brain Tumor YOLO model.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("configs/brain_tumor.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()
    evaluate_weights(args.weights, args.data, split=args.split)


if __name__ == "__main__":
    main()
