"""Explainable AI (XAI) Saliency Overlay Utilities for Brain Tumor MRI."""

from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np


def generate_box_attention_map(
    image_shape: Tuple[int, int],
    boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    confidences: Sequence[float],
) -> np.ndarray:
    """Create a smooth Gaussian spatial saliency map centered on predicted tumor regions.

    Useful as a lightweight fallback visualization when full gradient hooks (Grad-CAM)
    are unavailable, or for comparing ROI localization spread against activation maps.
    """
    h, w = image_shape
    heatmap = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]

    for (x1, y1, x2, y2), conf in zip(boxes_xyxy, confidences):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        sx = max(4.0, (x2 - x1) * 0.35)
        sy = max(4.0, (y2 - y1) * 0.35)
        blob = np.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2) + ((yy - cy) ** 2) / (2.0 * sy ** 2)))
        heatmap += float(conf) * blob

    max_val = float(heatmap.max())
    if max_val > 0.0:
        heatmap /= max_val
    return heatmap


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a [0, 1] saliency heatmap onto an RGB MRI slice using a thermal colormap."""
    import matplotlib

    cmap = matplotlib.colormaps["inferno"]
    colored = (cmap(np.clip(heatmap, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    base = rgb_image.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)
