"""FastAPI Service & Interactive Web Studio for Brain Tumor MRI Detection with YOLO."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

from src.explainability import generate_box_attention_map, overlay_heatmap
from src.preprocessing import preprocess_mri_slice

app = FastAPI(
    title="Brain Tumor MRI Detection API (YOLO)",
    description="Clinical decision-support web studio and stateless inference endpoint.",
    version="1.1.0",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DOCS_IMAGES_DIR = ROOT_DIR / "docs" / "images"
WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", str(ROOT_DIR / "weights" / "best.pt")))
SAMPLE_DIR = Path(
    os.getenv(
        "MRI_SAMPLE_DIR",
        r"C:\Users\krish\Downloads\Brain_Tumor_Object_Detection_Datasets\Brain_Tumor_Object_Detection_Datasets\test\images",
    )
)

if DOCS_IMAGES_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(DOCS_IMAGES_DIR)), name="assets")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _encode_png_b64(rgb_array: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_detections(rgb_array: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    canvas = Image.fromarray(rgb_array.copy())
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        name = det["class_name"]
        conf = det["confidence"]
        color = "#FB7185" if name.lower() in {"positive", "glioma", "meningioma", "pituitary"} else "#34D399"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{name} {conf:.2f}"
        draw.rectangle([x1, max(0, y1 - 18), x1 + len(label) * 7 + 8, y1], fill=color)
        draw.text((x1 + 4, max(0, y1 - 15)), label, fill="#0F172A")
    return np.array(canvas)


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> HTMLResponse:
    """Serve the interactive Brain Tumor YOLO + XAI Studio frontend."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service and model weight readiness status."""
    return {
        "status": "ok",
        "weights_path": str(WEIGHTS_PATH),
        "weights_loaded": WEIGHTS_PATH.exists(),
    }


@app.get("/samples")
def list_samples() -> Dict[str, List[str]]:
    """List up to 6 sample MRI slices if a local test dataset directory is available."""
    if not SAMPLE_DIR.exists():
        return {"samples": []}
    imgs = sorted([p.name for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    return {"samples": imgs[:6]}


@app.get("/sample/{filename}")
def get_sample(filename: str) -> FileResponse:
    """Serve a single local sample MRI slice safely by exact basename."""
    safe_name = Path(filename).name
    target = SAMPLE_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample MRI slice not found.")
    return FileResponse(str(target))


def _run_yolo(raw_bytes: bytes, conf: float, use_clahe: bool) -> Dict[str, Any]:
    if not WEIGHTS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Trained YOLO weights not found at '{WEIGHTS_PATH}'. Train or mount weights first.",
        )

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    prepped, _, _ = preprocess_mri_slice(np.array(pil_img), target_size=640, use_clahe=use_clahe)

    from ultralytics import YOLO  # type: ignore

    t0 = time.perf_counter()
    model = YOLO(str(WEIGHTS_PATH))
    result = model.predict(source=prepped, conf=conf, verbose=False)[0]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    detections: List[Dict[str, Any]] = []
    boxes_xyxy = []
    confs = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        score = float(box.conf[0].item())
        detections.append(
            {
                "class_id": cls_id,
                "class_name": result.names.get(cls_id, str(cls_id)),
                "confidence": round(score, 4),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
        boxes_xyxy.append((x1, y1, x2, y2))
        confs.append(score)

    return {
        "prepped": prepped,
        "detections": detections,
        "boxes_xyxy": boxes_xyxy,
        "confs": confs,
        "inference_ms": elapsed_ms,
    }


@app.post("/predict")
async def predict_tumor(file: UploadFile = File(...), conf: float = 0.25) -> Dict[str, Any]:
    """Run stateless MRI slice preprocessing and YOLO tumor localization."""
    raw_bytes = await file.read()
    out = _run_yolo(raw_bytes, conf=conf, use_clahe=True)
    return {
        "filename": file.filename,
        "detections": out["detections"],
        "inference_ms": out["inference_ms"],
        "disclaimer": "Clinical decision support only — verify with a radiologist.",
    }


@app.post("/predict_visual")
async def predict_visual(
    file: UploadFile = File(...),
    conf: float = 0.15,
    use_clahe: bool = True,
) -> Dict[str, Any]:
    """Run MRI detection and return base64 bounding-box and XAI saliency overlay images."""
    raw_bytes = await file.read()
    out = _run_yolo(raw_bytes, conf=conf, use_clahe=use_clahe)
    prepped = out["prepped"]

    annotated = _draw_detections(prepped, out["detections"])
    saliency = generate_box_attention_map(prepped.shape[:2], out["boxes_xyxy"], out["confs"])
    xai_img = overlay_heatmap(prepped, saliency)

    return {
        "filename": file.filename,
        "detections": out["detections"],
        "inference_ms": out["inference_ms"],
        "annotated_image_b64": _encode_png_b64(annotated),
        "xai_overlay_b64": _encode_png_b64(xai_img),
        "disclaimer": "Clinical decision support only — verify with a radiologist.",
    }
