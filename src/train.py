"""Training Entry Point for Brain Tumor Detection with Ultralytics YOLO."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml


def train_yolo(config_path: Path, project_dir: str = "runs/brain_tumor", name: str = "exp") -> None:
    """Launch Ultralytics YOLO training using an MRI-tuned YAML configuration."""
    from ultralytics import YOLO  # type: ignore

    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    model_weights = cfg.pop("model", "yolo11s.pt")
    model = YOLO(model_weights)
    model.train(project=project_dir, name=name, **cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO on Brain Tumor MRI dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_yolov8_mri.yaml"),
        help="Path to MRI training hyperparameter YAML.",
    )
    parser.add_argument("--project", type=str, default="runs/brain_tumor")
    parser.add_argument("--name", type=str, default="mri_yolo11s")
    args = parser.parse_args()
    train_yolo(args.config, project_dir=args.project, name=args.name)


if __name__ == "__main__":
    main()
