"""
ShelfDetector: inference class for ShelfVision.
Supports single image, batch, and live webcam stream.
Includes gap detection logic for out-of-stock flagging.
"""
import os
import json
import logging
from pathlib import Path
from typing import Union, List, Dict, Optional
import numpy as np
import cv2
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "models/shelfvision/train/weights/best.pt"
CONF_THRESHOLD = 0.35
GAP_THRESHOLD = 80  # pixels — minimum gap width to flag as out-of-stock


class ShelfDetector:
    """
    YOLOv8-based retail shelf product detector with gap detection.

    Usage:
        detector = ShelfDetector.load()
        result = detector.detect("shelf.jpg")
        annotated = detector.annotate("shelf.jpg", save_path="out.jpg")
        detector.stream()   # live webcam
    """

    def __init__(self, model, metadata=None):
        self.model = model
        self.metadata = metadata or {}

    @classmethod
    def load(cls, model_path: str = MODEL_PATH):
        logger.info(f"Loading model from {model_path}")
        model = YOLO(model_path)
        metadata = {}
        meta_path = Path(model_path).parent.parent / "metrics.json"
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
        return cls(model, metadata)

    def detect(self, image: Union[str, np.ndarray], conf: float = CONF_THRESHOLD) -> Dict:
        """
        Run detection on a single image.
        Returns dict with boxes, count, and gap analysis.
        """
        results = self.model(image, conf=conf, verbose=False)[0]
        boxes = results.boxes

        detections = []
        if boxes is not None and len(boxes):
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "x1": round(x1), "y1": round(y1),
                    "x2": round(x2), "y2": round(y2),
                    "confidence": round(float(box.conf[0]), 3),
                    "class": int(box.cls[0]),
                })

        gaps = self._detect_gaps(detections, image)

        return {
            "product_count": len(detections),
            "detections": detections,
            "gaps": gaps,
            "gap_count": len(gaps),
            "stock_status": "LOW STOCK" if gaps else "OK",
        }

    def _detect_gaps(self, detections: List[Dict], image) -> List[Dict]:
        """
        Detect horizontal gaps between products on each shelf row.
        Groups boxes by approximate shelf row (y-coordinate cluster),
        then finds large horizontal gaps between adjacent products.
        """
        if not detections:
            return []

        # Get image width
        if isinstance(image, str):
            img = cv2.imread(image)
            img_w = img.shape[1] if img is not None else 640
        elif isinstance(image, np.ndarray):
            img_w = image.shape[1]
        else:
            img_w = 640

        # Cluster boxes into rows by y-center
        rows = {}
        for det in detections:
            cy = (det["y1"] + det["y2"]) // 2
            row_key = cy // 80  # 80px row height bucket
            rows.setdefault(row_key, []).append(det)

        gaps = []
        for row_boxes in rows.values():
            sorted_boxes = sorted(row_boxes, key=lambda b: b["x1"])
            # Check gap between consecutive boxes
            prev_x2 = 0
            for box in sorted_boxes:
                gap_width = box["x1"] - prev_x2
                if gap_width > GAP_THRESHOLD:
                    gaps.append({
                        "x1": prev_x2,
                        "x2": box["x1"],
                        "gap_width_px": gap_width,
                        "severity": "HIGH" if gap_width > 150 else "MEDIUM",
                    })
                prev_x2 = box["x2"]
        return gaps

    def annotate(
        self,
        image: Union[str, np.ndarray],
        save_path: Optional[str] = None,
        conf: float = CONF_THRESHOLD,
    ) -> np.ndarray:
        """
        Run detection and draw bounding boxes + gap overlays.
        Returns annotated image as numpy array.
        """
        if isinstance(image, str):
            img = cv2.imread(image)
        else:
            img = image.copy()

        result = self.detect(image, conf=conf)

        # Draw product boxes
        for det in result["detections"]:
            cv2.rectangle(img, (det["x1"], det["y1"]), (det["x2"], det["y2"]), (0, 200, 0), 2)
            label = f"product {det['confidence']:.2f}"
            cv2.putText(img, label, (det["x1"], det["y1"] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)

        # Draw gap overlays
        for gap in result["gaps"]:
            color = (0, 0, 255) if gap["severity"] == "HIGH" else (0, 165, 255)
            cv2.rectangle(img, (gap["x1"], 0), (gap["x2"], img.shape[0]),
                          color, -1)
            overlay = img.copy()
            cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)

        # Info overlay
        status_color = (0, 0, 255) if result["gap_count"] > 0 else (0, 200, 0)
        cv2.putText(img, f"Products: {result['product_count']}  Gaps: {result['gap_count']}  {result['stock_status']}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        if save_path:
            cv2.imwrite(save_path, img)
            logger.info(f"Annotated image saved to {save_path}")

        return img

    def detect_batch(self, image_paths: List[str], conf: float = CONF_THRESHOLD) -> List[Dict]:
        """Run detection on a list of image paths."""
        return [self.detect(p, conf=conf) for p in image_paths]

    def stream(self, source: int = 0, conf: float = CONF_THRESHOLD):
        """Live webcam inference. Press 'q' to quit."""
        cap = cv2.VideoCapture(source)
        logger.info("Starting webcam stream. Press 'q' to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            annotated = self.annotate(frame, conf=conf)
            cv2.imshow("ShelfVision", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()

    def info(self) -> Dict:
        return {"model": "YOLOv8m (fine-tuned)", "metrics": self.metadata}


if __name__ == "__main__":
    import sys
    detector = ShelfDetector.load()
    if len(sys.argv) > 1:
        result = detector.detect(sys.argv[1])
        print(f"Products: {result['product_count']}, Gaps: {result['gap_count']}, Status: {result['stock_status']}")
        detector.annotate(sys.argv[1], save_path="outputs/annotated.jpg")
    else:
        logger.info("Usage: python detect.py <image_path>  OR  detector.stream() for webcam")
