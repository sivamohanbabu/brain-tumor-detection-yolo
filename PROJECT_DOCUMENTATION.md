# Brain Tumor Detection with YOLO: Project Documentation

## 1. Project Summary

This repository provides an end-to-end educational and research system for detecting
brain tumors in 2D MRI slices. It combines:

- MRI preprocessing and contrast enhancement
- Patient-level dataset splitting
- YOLO-based tumor detection
- Model training and evaluation
- Explainable AI overlays
- A FastAPI prediction service
- A Streamlit user interface

The system detects four output classes:

| Class ID | Name | Description |
| ---: | --- | --- |
| 0 | `glioma` | An infiltrative intra-axial tumor |
| 1 | `meningioma` | A usually extra-axial tumor associated with the dura |
| 2 | `pituitary` | A tumor located in the pituitary/sellar region |
| 3 | `no_tumor` | A healthy MRI slice or negative-control image |

This application is clinical decision support only. It does not replace a diagnosis
from a qualified radiologist.

## 2. Visual Code Map

![Visual explanation of project modules and data flow](docs/images/code_flow_overview.png)

The diagram follows each inference entry point into shared preprocessing and YOLO,
then shows how predictions reach the API, frontend, CLI, and explainability helpers.
The lower lane summarizes the separate dataset, training, and evaluation workflow.

### Demonstration Inference

![Demo image and actual checkpoint inference output](docs/images/demo_inference.png)

The demo used `runs/demo_overlay.png` with `weights/best.pt`, confidence `0.25`,
and IoU `0.45`. The checkpoint returned two detections named `negative` (class ID 0),
with confidence scores `0.4129` and `0.2948`. This does **not** match the four tumor
classes declared in `configs/brain_tumor.yaml`. The demo input is an existing
visualization overlay, not a raw clinical MRI. The result is included to demonstrate
the code path, not to validate tumor diagnosis. Use model weights trained for the
intended class mapping before interpreting medical images.

## 3. System Architecture

```text
MRI image
   |
   v
Preprocessing
Percentile normalization -> CLAHE -> 640 x 640 letterbox
   |
   v
Ultralytics YOLO11 model
   |
   v
Predicted class, confidence, and bounding box
   |
   +--> FastAPI /predict endpoint
   |
   +--> Streamlit interface
   |
   v
Detection table and XAI attention overlay
```

The application is stateless: an uploaded image is processed for the current
prediction and is not stored in a database or server-side image repository.

## 4. Repository Components

| Path | Purpose |
| --- | --- |
| `src/preprocessing.py` | MRI normalization, CLAHE, letterboxing, and box geometry |
| `src/dataset_utils.py` | Patient-level splitting and YOLO label validation |
| `src/train.py` | Starts Ultralytics YOLO training |
| `src/evaluate.py` | Computes mAP and clinical metrics |
| `src/inference.py` | Runs a single-image or batch-style inference workflow |
| `src/explainability.py` | Creates heatmap overlays for predicted regions |
| `app/api.py` | Provides the FastAPI REST endpoint |
| `app/frontend.py` | Provides the Streamlit graphical frontend |
| `configs/brain_tumor.yaml` | Defines dataset paths and the four class names |
| `configs/train_yolov8_mri.yaml` | Defines MRI-tuned training parameters |
| `weights/best.pt` | Trained model weights used by the API and frontend |
| `tests/test_preprocessing_and_labels.py` | Unit tests for core project behavior |

## 5. Code Explanation

### 5.1 MRI Preprocessing

The preprocessing implementation is in
[`src/preprocessing.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/preprocessing.py).

#### `normalize_mri_intensity`

This function:

1. Converts an input image to a floating-point array.
2. Computes the 1st and 99th intensity percentiles.
3. Clips extreme values.
4. Rescales the remaining intensities to the 0-255 range.

This reduces the effect of scanner-specific intensity outliers while preserving
the main brain tissue contrast.

#### `apply_clahe`

CLAHE improves local image contrast. OpenCV is used when available. The function
falls back to PIL auto-contrast if OpenCV is not installed.

#### `letterbox_resize`

This function preserves the original image aspect ratio. It:

1. Resizes the image so it fits within 640 by 640 pixels.
2. Calculates the horizontal and vertical padding.
3. Centers the resized image on a black square canvas.
4. Returns the RGB image, scale ratio, and padding offsets.

Letterboxing prevents incorrect tissue appearance caused by stretching a
non-square MRI image.

#### `preprocess_mri_slice`

This is the complete preprocessing pipeline:

```text
16-bit or grayscale MRI
  -> percentile normalization
  -> optional CLAHE
  -> 640 x 640 RGB letterbox
```

The output is ready for YOLO inference.

#### `xyxy_to_yolo`

Converts a bounding box from pixel coordinates:

```text
[x1, y1, x2, y2]
```

to normalized YOLO coordinates:

```text
[xc, yc, width, height]
```

All output coordinates are in the 0-1 range.

#### `compute_iou`

Calculates the overlap ratio between two boxes:

```text
IoU = intersection area / union area
```

#### `compute_ciou`

Extends IoU with:

- Distance between box centers
- Box aspect-ratio differences

This provides a more informative similarity metric for training and evaluation.

### 5.2 Dataset and Annotation Handling

The implementation is in
[`src/dataset_utils.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/dataset_utils.py).

#### `SliceRecord`

This frozen dataclass stores:

- `image_path`: location of an MRI slice
- `label_path`: location of its YOLO annotation
- `patient_id`: identifier used to prevent data leakage

#### `split_by_patient`

The function divides patient identifiers, not individual image slices. Every
slice belonging to one patient is assigned to only one split.

Default split ratios are:

- 70% training
- 15% validation
- 15% testing

The deterministic seed ensures reproducible splits.

#### `validate_yolo_label_lines`

Validates annotations in YOLO format:

```text
class_id xc yc width height
```

The function reports:

- Incorrect field counts
- Non-numeric values
- Invalid class identifiers
- Bounding coordinates outside the 0-1 range
- Invalid box width or height

### 5.3 Training

The entry point is
[`src/train.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/train.py).

#### `train_yolo`

This function:

1. Loads the YAML training configuration.
2. Removes `model` from the training keyword arguments.
3. Creates an Ultralytics `YOLO` model.
4. Starts training with the remaining settings.

MRI-specific settings are stored in
[`configs/train_yolov8_mri.yaml`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/configs/train_yolov8_mri.yaml).

Important safeguards include:

- No hue or saturation augmentation
- Mild brightness variation
- Mild rotation and scaling
- Left-right flipping
- No vertical flipping
- No mixup
- Mosaic disabled for the final 10 epochs

These settings preserve medically meaningful anatomy and grayscale information.

### 5.4 Evaluation

The implementation is in
[`src/evaluate.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/evaluate.py).

#### `compute_clinical_summary`

Computes:

- Precision
- Recall, also called sensitivity
- F1 score

The formulas are:

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * Precision * Recall / (Precision + Recall)
```

#### `evaluate_weights`

Loads model weights and runs the Ultralytics validation API. It prints:

- mAP at IoU threshold 0.50
- mAP over thresholds 0.50-0.95
- Mean precision
- Mean recall

### 5.5 Inference

The CLI implementation is in
[`src/inference.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/inference.py).

#### `predict_mri_image`

This function performs the complete inference workflow:

1. Loads and converts the image to grayscale.
2. Runs MRI preprocessing.
3. Loads the YOLO model.
4. Executes prediction with confidence and IoU thresholds.
5. Converts each YOLO box into a readable dictionary.
6. Optionally creates an explainability overlay.
7. Returns detections and a clinical disclaimer.

Each detection dictionary contains:

```text
class_id
class_name
confidence
bbox_xyxy
```

### 5.6 Explainability

The implementation is in
[`src/explainability.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/src/explainability.py).

#### `generate_box_attention_map`

This fallback XAI method creates a Gaussian blob around each detected box. The
blob intensity is weighted by the prediction confidence.

It does not calculate true neural-network gradient attribution. It should be
described as a lightweight box-attention visualization rather than Grad-CAM.

#### `overlay_heatmap`

Blends the generated attention map with the MRI image using an inferno thermal
colormap.

### 5.7 FastAPI Backend

The implementation is in
[`app/api.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/app/api.py).

#### `health_check`

Exposes `GET /health` and reports:

- Service status
- Configured weight path
- Whether weight files exist

#### `predict_tumor`

Exposes `POST /predict` and:

1. Checks that trained weights exist.
2. Reads the uploaded file.
3. Converts the image to grayscale.
4. Runs preprocessing.
5. Runs YOLO inference.
6. Returns JSON detections.

Example prediction response:

```json
{
  "filename": "slice.png",
  "detections": [
    {
      "class_id": 0,
      "class_name": "glioma",
      "confidence": 0.91,
      "bbox_xyxy": [120.5, 80.2, 300.4, 260.1]
    }
  ],
  "disclaimer": "Clinical decision support only — verify with a radiologist."
}
```

### 5.8 Streamlit Frontend

The implementation is in
[`app/frontend.py`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/app/frontend.py).

The frontend provides:

- MRI file upload
- Original and preprocessed image views
- Confidence threshold control
- NMS IoU threshold control
- Optional CLAHE preprocessing
- YOLO prediction execution
- Bounding-box visualization
- Detection confidence table
- XAI overlay
- Annotated PNG download

The model is cached with `st.cache_resource` so it is loaded only once for the
server process unless the weights path changes.

## 6. Dataset Configuration

[`configs/brain_tumor.yaml`](/C:/Users/krish/Downloads/BrainTumor%20detect%20with%20Yolo/configs/brain_tumor.yaml)
defines the YOLO dataset layout:

```text
data/brain_tumor_yolo/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

The image and label filenames must correspond. YOLO labels must contain normalized
`xc`, `yc`, `width`, and `height` values.

## 7. Execution Guide

### Install dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run unit tests

```powershell
python -m unittest tests/test_preprocessing_and_labels.py
```

### Start the API

```powershell
python -m uvicorn app.api:app --host 0.0.0.0 --port 8000
```

API addresses:

- Health: `http://127.0.0.1:8000/health`
- Swagger: `http://127.0.0.1:8000/docs`
- Prediction: `POST http://127.0.0.1:8000/predict`

### Start the Streamlit frontend

```powershell
python -m streamlit run app/frontend.py --server.address 0.0.0.0 --server.port 8501
```

Frontend address:

- `http://127.0.0.1:8501`

### Train a model

```powershell
python -m src.train --config configs/train_yolov8_mri.yaml
```

### Evaluate a model

```powershell
python -m src.evaluate --weights weights/best.pt --split test
```

### Run CLI inference

```powershell
python -m src.inference --weights weights/best.pt --image sample_mri.png --save-overlay overlay.png
```

## 8. Test Coverage

The unit test file covers:

- 16-bit MRI intensity normalization
- 640-pixel letterbox resizing
- Full preprocessing output shape
- XYXY to YOLO coordinate conversion
- IoU and CIoU calculations
- Patient-level zero-leakage splitting
- YOLO annotation validation
- Precision, recall, and saliency map behavior

## 9. Class Summary

The application output uses these medical classes:

| Class | YOLO meaning | Typical interpretation |
| --- | --- | --- |
| `glioma` | Class ID 0 | Diffuse or infiltrative brain lesion |
| `meningioma` | Class ID 1 | Dura-based, often well-circumscribed lesion |
| `pituitary` | Class ID 2 | Sellar or parasellar lesion |
| `no_tumor` | Class ID 3 | No detected tumor class |

The model result must be interpreted alongside image quality, patient history,
radiological context, and specialist review. The trained class predictor is not
sufficient for autonomous medical diagnosis.
