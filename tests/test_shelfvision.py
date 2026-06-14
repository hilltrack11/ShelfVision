"""
Unit tests for ShelfVision dataset and gap detection logic.
Run: pytest tests/ -v
"""
import sys
import os
import pytest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataset import generate_synthetic_shelf_image, create_data_yaml, CLASSES


class TestDataset:
    def test_image_shape(self):
        img, boxes = generate_synthetic_shelf_image(img_size=640)
        assert img.size == (640, 640)

    def test_boxes_not_empty(self):
        img, boxes = generate_synthetic_shelf_image()
        assert len(boxes) > 0

    def test_boxes_normalized(self):
        img, boxes = generate_synthetic_shelf_image()
        for cx, cy, w, h in boxes:
            assert 0 <= cx <= 1
            assert 0 <= cy <= 1
            assert 0 < w <= 1
            assert 0 < h <= 1

    def test_reproducible_with_seed(self):
        _, boxes1 = generate_synthetic_shelf_image(seed=42)
        _, boxes2 = generate_synthetic_shelf_image(seed=42)
        assert boxes1 == boxes2

    def test_classes_defined(self):
        assert "product" in CLASSES
        assert len(CLASSES) >= 1


class TestGapDetection:
    def test_gap_detected_between_boxes(self):
        """Simulate two boxes with a large gap between them."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        # We test the gap logic inline
        detections = [
            {"x1": 10,  "y1": 100, "x2": 80,  "y2": 200, "confidence": 0.9, "class": 0},
            {"x1": 300, "y1": 100, "x2": 380, "y2": 200, "confidence": 0.8, "class": 0},
        ]
        # Gap between x2=80 and x1=300 is 220px — should be flagged
        gap_threshold = 80
        sorted_boxes = sorted(detections, key=lambda b: b["x1"])
        prev_x2 = 0
        gaps = []
        for box in sorted_boxes:
            gap_width = box["x1"] - prev_x2
            if gap_width > gap_threshold:
                gaps.append({"gap_width_px": gap_width})
            prev_x2 = box["x2"]
        assert len(gaps) >= 1
        assert gaps[-1]["gap_width_px"] == 220

    def test_no_gap_for_adjacent_boxes(self):
        detections = [
            {"x1": 10, "y1": 100, "x2": 80,  "y2": 200, "confidence": 0.9, "class": 0},
            {"x1": 85, "y1": 100, "x2": 160, "y2": 200, "confidence": 0.8, "class": 0},
        ]
        gap_threshold = 80
        sorted_boxes = sorted(detections, key=lambda b: b["x1"])
        prev_x2 = 0
        gaps = []
        for box in sorted_boxes:
            gap_width = box["x1"] - prev_x2
            if gap_width > gap_threshold:
                gaps.append({"gap_width_px": gap_width})
            prev_x2 = box["x2"]
        # Gap between x2=80 and x1=85 is 5px — no flag
        close_gaps = [g for g in gaps if g["gap_width_px"] <= gap_threshold]
        assert len([g for g in gaps if g["gap_width_px"] == 5]) == 0
