"""
FastAPI endpoint for ShelfVision.
Upload an image → get annotated image back with product counts and gap alerts.
"""
import io
import logging
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
import numpy as np
import cv2
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ShelfVision API",
    description="Real-time retail shelf analytics using YOLOv8. Upload an image, get annotated output + gap alerts.",
    version="1.0.0",
)

_detector = None


@app.on_event("startup")
def startup():
    global _detector
    try:
        from detect import ShelfDetector
        _detector = ShelfDetector.load()
        logger.info("ShelfDetector loaded")
    except Exception as e:
        logger.warning(f"Detector not loaded: {e}. Run train.py first.")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _detector is not None}


@app.get("/model/info")
def model_info():
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _detector.info()


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """Upload an image → returns JSON with product count and gap analysis."""
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        result = _detector.detect(img)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error(f"Detection error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/detect/annotated")
async def detect_annotated(file: UploadFile = File(...)):
    """Upload an image → returns annotated image with bounding boxes and gap overlays."""
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        annotated = _detector.annotate(img)
        _, encoded = cv2.imencode(".jpg", annotated)
        return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/jpeg")
    except Exception as e:
        logger.error(f"Annotation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8001, reload=True)
