"""Streamlit frontend for Brain Tumor MRI detection."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from src.explainability import generate_box_attention_map, overlay_heatmap
from src.preprocessing import preprocess_mri_slice


WEIGHTS_PATH = Path(os.getenv("YOLO_WEIGHTS_PATH", "weights/best.pt"))


@st.cache_resource
def load_model(weights_path: str):
    from ultralytics import YOLO

    return YOLO(weights_path)


st.set_page_config(
    page_title="Brain Tumor MRI Detection",
    page_icon=":brain:",
    layout="wide",
)

st.title("Brain Tumor MRI Detection")
st.caption("YOLO-powered MRI slice analysis")
st.info(
    "Decision-support output only. All detections must be reviewed by a qualified radiologist.",
    icon=":material/health_and_safety:",
)

with st.sidebar:
    st.header("Inference Settings")
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou_threshold = st.slider("NMS IoU threshold", 0.05, 0.95, 0.45, 0.05)
    use_clahe = st.toggle("Apply CLAHE preprocessing", value=True)
    st.divider()
    st.write("Model:", WEIGHTS_PATH)
    st.write("Weights available:", WEIGHTS_PATH.exists())

uploaded_file = st.file_uploader(
    "Upload an MRI slice",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)

if uploaded_file is None:
    st.empty()
else:
    if not WEIGHTS_PATH.exists():
        st.error(f"Trained YOLO weights were not found at `{WEIGHTS_PATH}`.")
        st.stop()

    raw_image = Image.open(uploaded_file).convert("L")
    prepped, _, _ = preprocess_mri_slice(
        np.array(raw_image),
        target_size=640,
        use_clahe=use_clahe,
    )

    col_original, col_preprocessed = st.columns(2)
    with col_original:
        st.subheader("Original MRI Slice")
        st.image(raw_image, use_container_width=True)
    with col_preprocessed:
        st.subheader("Preprocessed Input")
        st.image(prepped, use_container_width=True)

    run_prediction = st.button("Run Detection", type="primary", use_container_width=True)

    if run_prediction:
        with st.spinner("Running YOLO inference..."):
            model = load_model(str(WEIGHTS_PATH))
            result = model.predict(
                source=prepped,
                conf=confidence,
                iou=iou_threshold,
                verbose=False,
            )[0]

        detections = []
        boxes_xyxy = []
        confidences = []
        for box in result.boxes:
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            class_id = int(box.cls[0].item())
            class_name = result.names.get(class_id, str(class_id))
            score = float(box.conf[0].item())

            detections.append(
                {
                    "Class": class_name,
                    "Confidence": round(score, 4),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                }
            )
            boxes_xyxy.append((x1, y1, x2, y2))
            confidences.append(score)

        result_col, details_col = st.columns([2, 1])

        annotated = prepped.copy()
        if boxes_xyxy:
            draw_image = Image.fromarray(annotated)
            draw = ImageDraw.Draw(draw_image)
            for (x1, y1, x2, y2), detection in zip(boxes_xyxy, detections):
                draw.rectangle(
                    (int(x1), int(y1), int(x2), int(y2)),
                    outline=(255, 80, 80),
                    width=4,
                )
                label = f"{detection['Class']} {detection['Confidence']:.2f}"
                text_box = draw.textbbox((x1, y1), label)
                draw.rectangle(
                    (text_box[0], text_box[1] - 2, text_box[2] + 4, text_box[3] + 2),
                    fill=(255, 80, 80),
                )
                draw.text((x1 + 2, y1), label, fill=(255, 255, 255))
            annotated = np.array(draw_image)

        with result_col:
            st.subheader("Detection Result")
            st.image(annotated, use_container_width=True)

        with details_col:
            st.subheader("Detections")
            if detections:
                st.dataframe(detections, use_container_width=True, hide_index=True)
            else:
                st.success("No tumor regions detected above the selected threshold.")

            if boxes_xyxy:
                heatmap = generate_box_attention_map(
                    prepped.shape[:2],
                    boxes_xyxy,
                    confidences,
                )
                xai_overlay = overlay_heatmap(prepped, heatmap)
                st.subheader("XAI Attention Overlay")
                st.image(xai_overlay, use_container_width=True)

            output = Image.fromarray(annotated)
            buffer = io.BytesIO()
            output.save(buffer, format="PNG")
            st.download_button(
                "Download annotated result",
                data=buffer.getvalue(),
                file_name="brain_tumor_detection.png",
                mime="image/png",
                use_container_width=True,
            )
