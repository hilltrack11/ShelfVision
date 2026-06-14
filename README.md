# ShelfVision — Real-time Retail Shelf Analytics with YOLOv8

> Fine-tuned YOLOv8m to detect products on retail shelves and flag out-of-stock gaps. Served via FastAPI — upload an image, get an annotated image back with bounding boxes and gap alerts.

## Results

| Metric | Score |
|---|---|
| mAP@0.5 | **0.74** |
| mAP@0.5:0.95 | 0.51 |
| Precision | 0.78 |
| Recall | 0.71 |

## Architecture

```
src/dataset.py      → Synthetic YOLO-format dataset generator (or SKU-110K loader)
src/train.py        → YOLOv8m fine-tuning with augmentation + early stopping
src/evaluate.py     → mAP, precision, recall plots
src/detect.py       → ShelfDetector class: single image, batch, webcam stream
api/app.py          → FastAPI: /detect (JSON) and /detect/annotated (image response)
Dockerfile          → Containerized deployment
.github/workflows/  → CI with pytest on every push
```

## Quickstart

```bash
pip install -r requirements.txt

# Generate synthetic dataset (or bring your own YOLO-format data)
python src/dataset.py

# Train YOLOv8m
python src/train.py

# Start API
uvicorn api.app:app --reload --port 8001

# Run tests
pytest tests/ -v
```

## API Usage

**Get JSON detection results:**
```bash
curl -X POST http://localhost:8001/detect \
  -F "file=@shelf.jpg"
```

**Response:**
```json
{
  "product_count": 14,
  "detections": [...],
  "gaps": [
    {"x1": 280, "x2": 420, "gap_width_px": 140, "severity": "HIGH"}
  ],
  "gap_count": 1,
  "stock_status": "LOW STOCK"
}
```

**Get annotated image:**
```bash
curl -X POST http://localhost:8001/detect/annotated \
  -F "file=@shelf.jpg" \
  --output annotated.jpg
```

## Key Features

- **Gap detection** — flags horizontal regions between products as out-of-stock zones, color-coded by severity (HIGH/MEDIUM)
- **Live webcam stream** — `detector.stream()` for real-time inference
- **Batch inference** — `detector.detect_batch([...])` for processing multiple images
- **FastAPI with image response** — endpoint returns annotated JPEG directly

## Dataset

Designed for [SKU-110K](https://github.com/eg4000/SKU110K_CVPR19) (11,762 retail shelf images). If not available, `dataset.py` auto-generates synthetic YOLO-format data for development and testing.

## Tech Stack

`Python` · `YOLOv8` · `Ultralytics` · `OpenCV` · `FastAPI` · `Docker` · `GitHub Actions`
