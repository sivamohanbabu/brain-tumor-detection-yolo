"""Stateless FastAPI Service for Brain Tumor MRI Detection with YOLO."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from src.preprocessing import preprocess_mri_slice

app = FastAPI(
    title="Brain Tumor MRI Detection API (YOLO)",
    description="Stateless clinical decision-support inference endpoint with CLAHE MRI preprocessing.",
    version="1.0.0",
)

WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", "weights/best.pt"))


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service and model weight readiness status."""
    return {
        "status": "ok",
        "weights_path": str(WEIGHTS_PATH),
        "weights_loaded": WEIGHTS_PATH.exists(),
    }


@app.post("/predict")
async def predict_tumor(file: UploadFile = File(...), conf: float = 0.25) -> Dict[str, Any]:
    """Run stateless MRI slice preprocessing and YOLO tumor localization."""
    if not WEIGHTS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Trained YOLO weights not found at '{WEIGHTS_PATH}'. Train or mount weights first.",
        )

    raw_bytes = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    prepped, _, _ = preprocess_mri_slice(np.array(pil_img), target_size=640, use_clahe=True)

    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(WEIGHTS_PATH))
    result = model.predict(source=prepped, conf=conf, verbose=False)[0]

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        detections.append(
            {
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)),
                "confidence": round(float(box.conf[0].item()), 4),
                "bbox_xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
            }
        )

    return {
        "filename": file.filename,
        "detections": detections,
        "disclaimer": "Clinical decision support only — verify with a radiologist.",
    }
