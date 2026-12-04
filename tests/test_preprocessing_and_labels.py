"""Unit tests for MRI preprocessing, IoU/CIoU geometry, and patient-level splitting.

Compatible with both `pytest` and Python's built-in `unittest` (`python -m unittest`).
"""

from pathlib import Path
import unittest
import numpy as np

from src.dataset_utils import SliceRecord, split_by_patient, validate_yolo_label_lines
from src.evaluate import compute_clinical_summary
from src.explainability import generate_box_attention_map, overlay_heatmap
from src.preprocessing import (
    compute_ciou,
    compute_iou,
    letterbox_resize,
    normalize_mri_intensity,
    preprocess_mri_slice,
    xyxy_to_yolo,
)


class TestBrainTumorYOLO(unittest.TestCase):
    def test_normalize_mri_intensity_handles_16bit_range(self) -> None:
        raw = np.linspace(0, 4095, 64 * 64, dtype=np.float32).reshape(64, 64)
        norm = normalize_mri_intensity(raw)
        self.assertEqual(norm.dtype, np.uint8)
        self.assertEqual(int(norm.min()), 0)
        self.assertEqual(int(norm.max()), 255)

    def test_letterbox_resize_preserves_square_output(self) -> None:
        img = np.zeros((240, 320), dtype=np.uint8)
        out, scale, (pad_x, pad_y) = letterbox_resize(img, target_size=640)
        self.assertEqual(out.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 2.0)
        self.assertEqual(pad_x, 0)
        self.assertEqual(pad_y, 80)

    def test_preprocess_mri_slice_pipeline(self) -> None:
        raw = np.random.default_rng(0).integers(0, 2000, size=(256, 256), dtype=np.uint16)
        prepped, scale, pads = preprocess_mri_slice(raw, target_size=640)
        self.assertEqual(prepped.shape, (640, 640, 3))
        self.assertEqual(prepped.dtype, np.uint8)
        self.assertGreater(scale, 0)
        self.assertEqual(pads, (0, 0))

    def test_xyxy_to_yolo_conversion(self) -> None:
        xc, yc, w, h = xyxy_to_yolo(100, 150, 300, 350, img_width=500, img_height=500)
        self.assertAlmostEqual(xc, 0.4)
        self.assertAlmostEqual(yc, 0.5)
        self.assertAlmostEqual(w, 0.4)
        self.assertAlmostEqual(h, 0.4)

    def test_iou_and_ciou_values(self) -> None:
        identical = (10.0, 10.0, 50.0, 50.0)
        self.assertAlmostEqual(compute_iou(identical, identical), 1.0)
        self.assertAlmostEqual(compute_ciou(identical, identical), 1.0, places=5)

        disjoint = (100.0, 100.0, 140.0, 140.0)
        self.assertEqual(compute_iou(identical, disjoint), 0.0)
        self.assertLess(compute_ciou(identical, disjoint), 0.0)

    def test_patient_split_has_zero_leakage(self) -> None:
        records = [
            SliceRecord(Path(f"p{pid}_s{sid}.png"), Path(f"p{pid}_s{sid}.txt"), f"patient_{pid}")
            for pid in range(10)
            for sid in range(4)
        ]
        splits = split_by_patient(records, train_ratio=0.7, val_ratio=0.15, seed=7)
        train_p = {r.patient_id for r in splits["train"]}
        val_p = {r.patient_id for r in splits["val"]}
        test_p = {r.patient_id for r in splits["test"]}

        self.assertTrue(train_p.isdisjoint(val_p))
        self.assertTrue(train_p.isdisjoint(test_p))
        self.assertTrue(val_p.isdisjoint(test_p))
        self.assertEqual(len(splits["train"]) + len(splits["val"]) + len(splits["test"]), 40)

    def test_validate_yolo_label_lines(self) -> None:
        valid = ["0 0.500 0.500 0.250 0.300", "2 0.45 0.60 0.12 0.15"]
        self.assertEqual(validate_yolo_label_lines(valid, num_classes=4), [])

        invalid = ["5 0.5 0.5 0.2 0.2", "0 1.2 0.5 0.2 0.2", "bad line"]
        errors = validate_yolo_label_lines(invalid, num_classes=4)
        self.assertEqual(len(errors), 3)

    def test_clinical_summary_and_saliency(self) -> None:
        metrics = compute_clinical_summary(tp=90, fp=5, fn=10)
        self.assertAlmostEqual(metrics["precision"], 90 / 95)
        self.assertAlmostEqual(metrics["recall"], 0.90)

        heatmap = generate_box_attention_map((128, 128), [(32, 32, 64, 64)], [0.95])
        self.assertEqual(heatmap.shape, (128, 128))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)

        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        blended = overlay_heatmap(rgb, heatmap)
        self.assertEqual(blended.shape, (128, 128, 3))
        self.assertEqual(blended.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
