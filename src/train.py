"""
Fine-tune YOLOv8m on retail shelf dataset.
Logs metrics and saves best weights.
"""
import os
import json
import logging
import argparse
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_WEIGHTS = "yolov8m.pt"
OUTPUT_DIR = "models/shelfvision"


def train(
    data_yaml: str = "data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = None,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info(f"Loading base model: {MODEL_WEIGHTS}")
    model = YOLO(MODEL_WEIGHTS)

    logger.info("Starting training...")
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device or ("0" if __import__("torch").cuda.is_available() else "cpu"),
        project=OUTPUT_DIR,
        name="train",
        exist_ok=True,
        patience=10,           # early stopping
        save=True,
        plots=True,
        augment=True,
        mosaic=1.0,
        mixup=0.1,
        degrees=5.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        verbose=True,
    )

    # Validate
    logger.info("Running validation...")
    val_results = model.val(data=data_yaml)

    metrics = {
        "mAP50": float(val_results.box.map50),
        "mAP50_95": float(val_results.box.map),
        "precision": float(val_results.box.mp),
        "recall": float(val_results.box.mr),
    }

    with open(f"{OUTPUT_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    best_weights = Path(OUTPUT_DIR) / "train" / "weights" / "best.pt"
    logger.info(f"Best weights: {best_weights}")
    logger.info(f"Metrics: {metrics}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    train(data_yaml=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
