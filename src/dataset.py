"""
Dataset preparation for ShelfVision — YOLOv8 retail shelf analytics.
Downloads SKU-110K or generates synthetic YOLO-format data for demo.
"""
import os
import json
import random
import shutil
import logging
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASSES = ["product"]
DATA_ROOT = Path("data")
IMG_SIZE = 640


def create_data_yaml():
    yaml_content = f"""path: {DATA_ROOT.absolute()}
train: images/train
val: images/val
test: images/test

nc: {len(CLASSES)}
names: {CLASSES}
"""
    with open("data.yaml", "w") as f:
        f.write(yaml_content)
    logger.info("data.yaml created")


def generate_synthetic_shelf_image(img_size=640, n_products=None, seed=None):
    """
    Generate a synthetic shelf image with product bounding boxes.
    Returns: PIL Image, list of (cx, cy, w, h) normalized YOLO boxes
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    img = Image.new("RGB", (img_size, img_size), color=(240, 235, 220))
    draw = ImageDraw.Draw(img)

    # Draw shelf lines
    n_shelves = random.randint(2, 4)
    shelf_ys = sorted(random.sample(range(100, img_size - 100, 30), n_shelves))
    for sy in shelf_ys:
        draw.rectangle([0, sy + 60, img_size, sy + 70], fill=(150, 120, 80))

    boxes = []
    n_products = n_products or random.randint(6, 20)

    for _ in range(n_products):
        shelf_y = random.choice(shelf_ys)
        w = random.randint(40, 90)
        h = random.randint(50, 100)
        x1 = random.randint(10, img_size - w - 10)
        y1 = shelf_y - h + random.randint(-10, 10)
        y1 = max(5, min(y1, img_size - h - 5))
        x2, y2 = x1 + w, y1 + h

        color = tuple(random.randint(50, 220) for _ in range(3))
        draw.rectangle([x1, y1, x2, y2], fill=color, outline=(30, 30, 30), width=2)

        # YOLO format: normalized cx, cy, w, h
        cx = (x1 + x2) / 2 / img_size
        cy = (y1 + y2) / 2 / img_size
        nw = (x2 - x1) / img_size
        nh = (y2 - y1) / img_size
        boxes.append((cx, cy, nw, nh))

    return img, boxes


def generate_dataset(n_train=500, n_val=100, n_test=50):
    """Generate a synthetic YOLO-format dataset."""
    splits = {"train": n_train, "val": n_val, "test": n_test}

    for split, n in splits.items():
        img_dir = DATA_ROOT / "images" / split
        lbl_dir = DATA_ROOT / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Generating {n} {split} images...")
        for i in range(n):
            img, boxes = generate_synthetic_shelf_image(seed=hash(f"{split}_{i}") % 10000)
            img_path = img_dir / f"shelf_{i:04d}.jpg"
            lbl_path = lbl_dir / f"shelf_{i:04d}.txt"

            img.save(img_path, quality=90)
            with open(lbl_path, "w") as f:
                for cx, cy, w, h in boxes:
                    f.write(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    create_data_yaml()
    logger.info(f"Dataset ready at {DATA_ROOT.absolute()}")


if __name__ == "__main__":
    generate_dataset()
