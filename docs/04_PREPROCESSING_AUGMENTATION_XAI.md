# MRI Preprocessing, Patient-Safe Splitting, Augmentation & Explainable AI (XAI)

---

## 1. Medical Image Formats: From 3D Volumes to 2D YOLO Slices

Clinical MRI scanners output **DICOM (`.dcm`)** or **NIfTI (`.nii` / `.nii.gz`)** files—usually 12-bit or 16-bit grayscale intensity arrays (`0` to `4095+`), **not** standard 8-bit RGB (`0` to `255`) images.

### Step-by-Step Normalization Pipeline (`src/preprocessing.py`)

1. **Percentile Intensity Clipping (1st–99th percentile):** Removes extreme outlier pixels (e.g., metallic dental implants or background noise spikes) that otherwise compress brain tissue dynamic range.
2. **Z-Score / Min-Max Rescaling:** Standardizes pixel distributions across different MRI scanners (1.5T vs. 3.0T, Siemens vs. GE) into `[0, 255]` `uint8`.
3. **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Enhances local contrast between subtle tumor parenchyma, necrotic cores, and surrounding white/gray matter without over-amplifying uniform background noise (`clipLimit=2.0, tileGridSize=(8, 8)`).
4. **Aspect-Ratio Preserving Letterbox Resize:** Pads and scales slices to `640 × 640` instead of stretching—preventing geometric distortion of round meningiomas or midline anatomical landmarks.
5. **3-Channel Stacking:** Replicates the preprocessed grayscale slice into `(H, W, 3)` (or stacks `[T1, T1ce, FLAIR]` into R, G, B channels for multi-modal BraTS inputs!) to match COCO-pretrained YOLO stem weights.

---

## 2. The #1 Silent Bug in Medical AI: Slice-Level Data Leakage

A single patient's 3D MRI scan contains **100–200 adjacent 2D slices**. Adjacent slices (`slice_42.png` and `slice_43.png`) are nearly identical anatomically.

- **Wrong (Random Image Split):** Shuffling all 2D slices randomly puts `slice_42` in `train` and `slice_43` in `val`. The model memorizes the patient's skull shape rather than tumor pathology, yielding an inflated **99% validation mAP** that collapses to **65% on new patients**.
- **Right (Patient-Level Group Split in `src/dataset_utils.py`):** Group all slices by `patient_id` first (`GroupShuffleSplit`), ensuring **zero patient overlap** across `train / val / test`.

---

## 3. MRI-Safe vs. Harmful Data Augmentations

Natural-image YOLO defaults can *hurt* medical accuracy if applied blindly:

| Augmentation | Setting in `train_yolov8_mri.yaml` | Why? |
| :--- | :--- | :--- |
| **`hsv_h: 0.0`, `hsv_s: 0.0`** | **Disabled** | MRI scans have no real hue/saturation; shifting RGB channels introduces unnatural color artifacts |
| **`hsv_v: 0.15`** | **Mild** | Simulates scanner gain/brightness variability across hospitals |
| **`fliplr: 0.5`** | **Enabled** | Left-right brain hemisphere symmetry is anatomically plausible |
| **`flipud: 0.0`** | **Disabled** | Upside-down brain scans (`anterior <-> posterior`) violate anatomical priors (pituitary is always inferior/central) |
| **`degrees: 15.0`** | **Mild (±15°)** | Simulates slight patient head tilt inside the MRI coil |
| **`mosaic: 0.5`, `close_mosaic: 10`** | **Moderate -> Off** | Aids multi-scale context early, then disables for clean anatomical fine-tuning in the last 10 epochs |
| **`mixup: 0.0`** | **Disabled** | Alpha-blending two different patients' brains creates biologically impossible double-skull ghosts |

---

## 4. Explainable AI (XAI): Making Predictions Trustworthy for Radiologists

A bounding box alone says *"where"*, not *"why"*. Clinical AI systems pair YOLO predictions with **spatial saliency heatmaps** (Grad-CAM / Eigen-CAM):

1. **Extract Deep Feature Activations** from the final backbone/neck convolutional layer (`P4`/`P5` or `C2PSA`).
2. **Compute Principal Activation / Gradient Weights** highlighting which spatial pixels drove the class logit (`Glioma`, `Meningioma`, `Pituitary`).
3. **Overlay Jet/Inferno Heatmap** onto the original MRI slice inside [`src/explainability.py`](../src/explainability.py).

**Clinical Sanity Check:** If the heatmap glows on the **tumor core/margin**, the model learned true pathology. If it glows on a **corner text marker or skull artifact**, the dataset has spurious bias that must be cleaned before deployment.

---

## 5. Deployment & Clinical Safety Checklist

- **Export Optimization:** Export trained `.pt` weights to **ONNX** or **TensorRT (FP16)** for 2–4× faster hospital workstation inference (`yolo export model=best.pt format=onnx`).
- **Clinical Decision Support Only:** Automated detections are strictly **triage / second-reader aids**—never standalone diagnoses without board-certified neuroradiologist review.
- **Privacy (HIPAA / GDPR):** Strip DICOM patient metadata (`PatientName`, `PatientID`, `BirthDate`) before inference, or adopt **Federated Learning** (Monisha & Rahman, 2025) so raw scans never leave hospital premises.
