"""Single/Batch MRI Inference with CLAHE Preprocessing and XAI Saliency Overlay."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from PIL import Image

from src.explainability import generate_box_attention_map, overlay_heatmap
from src.preprocessing import preprocess_mri_slice


CLINICAL_DISCLAIMER = (
    "Decision-support output only. Must be reviewed by a qualified radiologist."
)


def predict_mri_image(
    weights_path: Path,
    image_path: Path,
    conf: float = 0.25,
    iou: float = 0.45,
    save_overlay: Path | None = None,
) -> Dict[str, Any]:
    """Preprocess an MRI slice, run YOLO detection, and optionally save XAI overlay."""
    from ultralytics import YOLO  # type: ignore

    raw = np.array(Image.open(image_path).convert("L"))
    prepped, _, _ = preprocess_mri_slice(raw, target_size=640, use_clahe=True)

    model = YOLO(str(weights_path))
    results = model.predict(source=prepped, conf=conf, iou=iou, verbose=False)
    result = results[0]

    detections: List[Dict[str, Any]] = []
    boxes_xyxy = []
    confs = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        score = float(box.conf[0].item())
        cls_id = int(box.cls[0].item())
        cls_name = result.names.get(cls_id, str(cls_id))
        detections.append(
            {
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(score, 4),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
        boxes_xyxy.append((x1, y1, x2, y2))
        confs.append(score)

    if save_overlay is not None:
        saliency = generate_box_attention_map(prepped.shape[:2], boxes_xyxy, confs)
        blended = overlay_heatmap(prepped, saliency)
        Image.fromarray(blended).save(save_overlay)

    return {
        "image": str(image_path),
        "detections": detections,
        "disclaimer": CLINICAL_DISCLAIMER,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Brain Tumor MRI inference with YOLO.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--save-overlay", type=Path, default=None)
    args = parser.parse_args()

    output = predict_mri_image(
        args.weights,
        args.image,
        conf=args.conf,
        iou=args.iou,
        save_overlay=args.save_overlay,
    )
    print(output)


if __name__ == "__main__":
    main()
