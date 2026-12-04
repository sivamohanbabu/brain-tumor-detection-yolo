"""MRI Slice Preprocessing Utilities for YOLO Brain Tumor Detection.

Implements:
- Percentile intensity clipping & Z-score / min-max normalization
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Aspect-ratio preserving letterbox resizing
- Bounding-box coordinate conversion (xyxy <-> normalized YOLO xywh)
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
from PIL import Image, ImageOps


def normalize_mri_intensity(
    image: np.ndarray,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> np.ndarray:
    """Clip extreme MRI intensity outliers and rescale to uint8 [0, 255]."""
    arr = image.astype(np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)

    low = float(np.percentile(arr, lower_pct))
    high = float(np.percentile(arr, upper_pct))
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)

    clipped = np.clip(arr, low, high)
    scaled = (clipped - low) / (high - low) * 255.0
    return scaled.astype(np.uint8)


def apply_clahe(
    gray_uint8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local MRI soft-tissue contrast using CLAHE (falls back to autocontrast if cv2 absent)."""
    try:
        import cv2  # type: ignore

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(gray_uint8)
    except ImportError:
        pil_img = Image.fromarray(gray_uint8, mode="L")
        return np.array(ImageOps.autocontrast(pil_img, cutoff=1), dtype=np.uint8)


def letterbox_resize(
    image: np.ndarray,
    target_size: int = 640,
    pad_value: int = 0,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image preserving aspect ratio and pad symmetrically to (target_size, target_size).

    Returns:
        (padded_rgb_image, scale_ratio, (pad_left, pad_top))
    """
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)

    h, w = image.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    pil_resized = Image.fromarray(image).resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)

    pad_left = (target_size - new_w) // 2
    pad_top = (target_size - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = np.array(pil_resized, dtype=np.uint8)
    return canvas, scale, (pad_left, pad_top)


def preprocess_mri_slice(
    raw_slice: np.ndarray,
    target_size: int = 640,
    use_clahe: bool = True,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Run full MRI preprocessing pipeline: percentile clip -> CLAHE -> 3-channel letterbox."""
    norm = normalize_mri_intensity(raw_slice)
    enhanced = apply_clahe(norm) if use_clahe else norm
    return letterbox_resize(enhanced, target_size=target_size)


def xyxy_to_yolo(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_width: int,
    img_height: int,
) -> Tuple[float, float, float, float]:
    """Convert pixel [x1, y1, x2, y2] box into normalized YOLO [xc, yc, w, h] in [0, 1]."""
    if img_width <= 0 or img_height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid bounding box: x2 > x1 and y2 > y1 required.")

    xc = ((x1 + x2) / 2.0) / img_width
    yc = ((y1 + y2) / 2.0) / img_height
    bw = (x2 - x1) / img_width
    bh = (y2 - y1) / img_height
    return (
        float(np.clip(xc, 0.0, 1.0)),
        float(np.clip(yc, 0.0, 1.0)),
        float(np.clip(bw, 0.0, 1.0)),
        float(np.clip(bh, 0.0, 1.0)),
    )


def compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_ciou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Complete-IoU (CIoU) similarity in (-1, 1] following Zheng et al. (AAAI 2020)."""
    iou = compute_iou(box_a, box_b)
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    wa, ha = max(1e-6, ax2 - ax1), max(1e-6, ay2 - ay1)
    wb, hb = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
    cxa, cya = (ax1 + ax2) / 2.0, (ay1 + ay2) / 2.0
    cxf, cyf = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0

    rho2 = (cxa - cxf) ** 2 + (cya - cyf) ** 2
    enc_w = max(ax2, bx2) - min(ax1, bx1)
    enc_h = max(ay2, by2) - min(ay1, by1)
    c2 = max(1e-6, enc_w ** 2 + enc_h ** 2)

    v = (4.0 / (np.pi ** 2)) * (np.arctan(wb / hb) - np.arctan(wa / ha)) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = v / ((1.0 - iou) + v + 1e-6)

    return float(iou - (rho2 / c2 + alpha * v))
