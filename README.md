# Brain Tumor Detection with YOLO (Theory, Research Foundations & Implementation)

![End-to-End Brain Tumor Detection Pipeline with YOLO](docs/images/01_yolo_mri_pipeline.jpg)

A complete, educational, and modular repository covering **Brain Tumor Detection from MRI Scans using YOLO (YOLOv8 / YOLO11)**—combining deep theoretical foundations, visual architectural diagrams, verified academic research citations (2015–2026), MRI-safe preprocessing, patient-level splitting, explainable AI overlays, FastAPI inference serving, and a Streamlit frontend.

---

## App Demo: Test Image and Inference

The figure below shows an inference run using the repository's existing demo overlay
image with `weights/best.pt`, confidence `0.25`, and IoU `0.45`.

![Demo MRI input and YOLO inference output](docs/images/demo_inference.png)

**Important:** this checkpoint returned two detections labelled `negative` (class 0,
confidence 0.4129 and 0.2948). That label does not match the four tumor classes in
`configs/brain_tumor.yaml`; the image is an existing visualization, not a raw clinical
MRI. Use a checkpoint trained for the configured tumor classes and have all results
reviewed by a qualified radiologist.

## Code Flow at a Glance

![Visual explanation of project modules and data flow](docs/images/code_flow_overview.png)

For detailed explanations of each module and function, see
[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md).

## 1. Visual Overview: Clinical Classes & Pipeline

![Brain Tumor MRI Detection Classes](docs/images/02_mri_tumor_classes.jpg)

| Class ID | Tumor Type | Radiological & Spatial Characteristics | Primary YOLO Detection Scale |
| :---: | :--- | :--- | :--- |
| **`0`** | **Glioma** | Intra-axial, irregular/infiltrative margins with surrounding edema | `P4` (40×40) & `P5` (20×20) |
| **`1`** | **Meningioma** | Extra-axial, well-circumscribed, often attached to the dura/skull wall | `P4` (40×40) |
| **`2`** | **Pituitary Tumor** | Small, centrally located within the sella turcica at the skull base | `P3` (80×80) high-res grid |
| **`3`** | **No Tumor** | Healthy brain anatomy (negative control reducing false-positive alarms) | Full-slice suppression |

---

## 2. Complete Theory & Concept Guides

Read the four structured chapters in `docs/` for the full mathematical, visual, and clinical explanation:

1. **[01 — Foundations & Complete Theory](docs/01_FOUNDATIONS_AND_THEORY.md)**
   - Why Single-Shot Detection (YOLO) outperforms region-proposal pipelines on MRI
   - MRI Pulse Sequences (**T1, T1ce, T2, FLAIR**) and what each reveals
   - **Backbone (`C2f` / `C3k2`, `SPPF`, `C2PSA`) $\rightarrow$ Neck (`FPN` + `PAN`) $\rightarrow$ Anchor-Free Decoupled Head**
   - Mathematical Losses: **Complete-IoU (CIoU)**, **Distribution Focal Loss (DFL)** for blurry tumor edges, **BCE**, and **Non-Maximum Suppression (NMS)**
   - Clinical Evaluation Metrics: Precision, **Recall (Sensitivity)**, F1, Precision–Recall curves, `mAP@0.5`, and `mAP@0.5:0.95`
2. **[02 — YOLO Evolution & Medical Hybrids (2016–2026)](docs/02_YOLO_EVOLUTION_AND_ARCHITECTURE.md)**
   - Step-by-step progression from **YOLOv1 (2016)** $\rightarrow$ **YOLOv3** $\rightarrow$ **YOLOv4/CSPNet** $\rightarrow$ **YOLOv5** $\rightarrow$ **YOLOv8** $\rightarrow$ **YOLOv10 (NMS-Free)** $\rightarrow$ **YOLO11**
   - Why recent medical papers add CBAM/CPCA attention, Vision Transformers, Ghost Convolutions, and Federated Learning
3. **[03 — Academic Research Papers & System Mapping](docs/03_RESEARCH_PAPERS_AND_MAPPING.md)**
   - Foundational object detection & bounding-box loss papers
   - Benchmark MRI datasets (**BraTS**, Menze et al. 2015; **Figshare CE-MRI**, Cheng et al. 2015)
   - Recent 2024–2026 Brain Tumor YOLO papers (**YOLO-NeuroBoost**, **ViT+Ghost+RT-DETR YOLOv8**, **Federated YOLOv11**, **CDCP-YOLO**)
4. **[04 — MRI Preprocessing, Patient-Safe Splits & Explainable AI](docs/04_PREPROCESSING_AUGMENTATION_XAI.md)**
   - Percentile intensity clipping, **CLAHE** contrast enhancement, and letterbox resizing
   - Avoiding **slice-level data leakage** via patient-grouped splitting
   - MRI-safe vs. harmful augmentations (why `hsv_h`/`hsv_s` and `flipud` are disabled)
   - Saliency / Grad-CAM overlays and clinical deployment best practices

---

## 3. Core Visual Diagrams Included

| Architecture Anatomy | Localization Loss Math |
| :---: | :---: |
| ![YOLO Architecture Anatomy](docs/images/03_yolo_architecture_anatomy.png) | ![IoU CIoU DFL Math](docs/images/04_iou_ciou_dfl_nms.png) |

| YOLO Evolution Timeline (2016–2026) | Clinical Evaluation Metrics |
| :---: | :---: |
| ![YOLO Evolution Timeline](docs/images/05_yolo_evolution_timeline.png) | ![PR Curve and Confusion Matrix](docs/images/06_metrics_pr_confusion_matrix.png) |

---

## 4. Research-to-Implementation Mapping Table

*(Full citations and paper analyses available in [docs/03_RESEARCH_PAPERS_AND_MAPPING.md](docs/03_RESEARCH_PAPERS_AND_MAPPING.md).)*

| Paper / Pattern | Problem Solved in Brain Tumor MRI | Implementation in This Repository |
| :--- | :--- | :--- |
| **Redmon et al. YOLO (2016) & YOLOv3 (2018)** | Slow 2-stage region proposals & missed small pituitary adenomas | Single-pass 3-scale (`P3`/`P4`/`P5`) inference in [`src/inference.py`](src/inference.py) |
| **FPN (2017) + PANet (2018) + CSPNet (2020)** | Scale mismatch between small pituitary & large glioma masses | Bidirectional PAN-FPN + `C2f`/`C3k2` blocks in [`src/train.py`](src/train.py) |
| **Zheng et al. CIoU (2020) & DFL** | Vanishing box gradients & blurry diffuse glioma boundaries | `box: 7.5` (CIoU) + `dfl: 1.5` in [`configs/train_yolov8_mri.yaml`](configs/train_yolov8_mri.yaml) |
| **Menze et al. BraTS (2015)** | Scanner intensity variance & low-contrast soft tissue | Percentile clipping & CLAHE enhancement in [`src/preprocessing.py`](src/preprocessing.py) |
| **Cheng et al. Figshare CE-MRI (2015)** | Multi-class taxonomy & slice-level patient data leakage | 4-class [`configs/brain_tumor.yaml`](configs/brain_tumor.yaml) + patient-grouped splits in [`src/dataset_utils.py`](src/dataset_utils.py) |
| **YOLO-NeuroBoost (2024) & CDCP-YOLO (2025/26)** | Low-contrast lesion edges & clinician black-box skepticism | `C2PSA` spatial attention (`yolo11s.pt`) + saliency overlays in [`src/explainability.py`](src/explainability.py) |
| **Federated YOLOv11 (2025) & Clinical Serving** | Patient privacy (HIPAA/GDPR) & rapid PACS/web triage | Stateless FastAPI endpoint in [`app/api.py`](app/api.py) + strict data exclusions in [`.gitignore`](.gitignore) |

---

## 5. Repository Structure

```text
BrainTumer detect with Yolo/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── brain_tumor.yaml               # 4-class YOLO dataset schema
│   └── train_yolov8_mri.yaml          # MRI-safe hyperparameters & loss gains
├── docs/
│   ├── 01_FOUNDATIONS_AND_THEORY.md
│   ├── 02_YOLO_EVOLUTION_AND_ARCHITECTURE.md
│   ├── 03_RESEARCH_PAPERS_AND_MAPPING.md
│   ├── 04_PREPROCESSING_AUGMENTATION_XAI.md
│   └── images/                        # Architecture, math, timeline & MRI visuals
├── src/
│   ├── preprocessing.py               # Percentile norm, CLAHE, letterbox, IoU/CIoU math
│   ├── dataset_utils.py               # Zero-leakage patient splitter & label validator
│   ├── train.py                       # Ultralytics YOLO MRI trainer
│   ├── evaluate.py                    # mAP@0.5, mAP@0.5:0.95 & clinical summary
│   ├── inference.py                   # Single-slice MRI inference + XAI overlay
│   └── explainability.py              # Saliency heatmap generation & blending
├── app/
│   └── api.py                         # Stateless FastAPI prediction endpoint
└── tests/
    └── test_preprocessing_and_labels.py
```

---

## 6. Quickstart

### Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run Unit Tests
```bash
pytest -v
```

### Train on Your YOLO-Formatted Brain MRI Dataset
1. Place dataset splits inside `data/brain_tumor_yolo/images/{train,val,test}` and `labels/{train,val,test}` (matching [`configs/brain_tumor.yaml`](configs/brain_tumor.yaml)).
2. Launch training:
```bash
python -m src.train --config configs/train_yolov8_mri.yaml
```

### Evaluate & Run Inference with XAI Overlay
```bash
python -m src.evaluate --weights runs/brain_tumor/mri_yolo11s/weights/best.pt --split test
python -m src.inference --weights runs/brain_tumor/mri_yolo11s/weights/best.pt --image sample_mri.png --save-overlay overlay.png
```

### Serve via FastAPI
```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

### Launch the Streamlit Frontend
```bash
python -m streamlit run app/frontend.py
```

The frontend is available at `http://localhost:8501`. It supports MRI image upload,
CLAHE preprocessing, confidence and IoU controls, YOLO detections, XAI overlays,
and annotated result downloads.

## Complete Project Documentation

See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for the complete project summary,
system architecture, class explanations, module documentation, and code walkthrough.

> **Clinical Disclaimer:** This repository is intended for educational and research decision-support workflows only. Automated predictions must always be verified by a qualified radiologist.
