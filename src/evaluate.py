"""
Evaluation: mAP scores, PR curves, per-class breakdown.
"""
import os
import json
import logging
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
os.makedirs("outputs", exist_ok=True)


def evaluate(model_path: str = "models/shelfvision/train/weights/best.pt", data_yaml: str = "data.yaml"):
    model = YOLO(model_path)
    results = model.val(data=data_yaml, plots=True, save_json=True)

    metrics = {
        "mAP50": float(results.box.map50),
        "mAP50_95": float(results.box.map),
        "precision": float(results.box.mp),
        "recall": float(results.box.mr),
    }

    logger.info(f"Evaluation Results:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}")

    with open("outputs/eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Plot metrics bar chart
    plt.figure(figsize=(7, 4))
    plt.bar(metrics.keys(), metrics.values(), color=["steelblue", "coral", "green", "orange"])
    plt.ylim(0, 1)
    plt.title("ShelfVision — Evaluation Metrics")
    plt.ylabel("Score")
    for i, (k, v) in enumerate(metrics.items()):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/eval_metrics.png", dpi=150)
    plt.close()
    logger.info("Plots saved to outputs/")
    return metrics


if __name__ == "__main__":
    evaluate()
