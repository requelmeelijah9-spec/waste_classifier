"""FastAPI backend for the Automated Waste Classification System Using YOLOv8."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    ALLOWED_IMAGE_TYPES,
    ALLOWED_VIDEO_TYPES,
    BASE_DIR,
    CATEGORY_INFO,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    MAX_IMAGE_BYTES,
    MAX_VIDEO_BYTES,
    WASTE_CLASSES,
)
from app.detector import WasteDetector

FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_VIDEO_DIR = Path(tempfile.gettempdir()) / "waste_classifier_videos"
OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

_detector: Optional[WasteDetector] = None


def get_detector() -> WasteDetector:
    global _detector
    if _detector is None:
        _detector = WasteDetector()
    return _detector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Preload YOLOv8 model at startup so first request is fast
    get_detector()
    yield


app = FastAPI(
    title="Automated Waste Classification System (YOLOv8)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    detector = get_detector()
    return {
        "status": "ok",
        "model_mode": detector.model_mode,
        "weights_source": detector.weights_source,
        "classes": WASTE_CLASSES,
    }


@app.get("/api/categories")
async def get_categories() -> Dict[str, Any]:
    return {
        "classes": WASTE_CLASSES,
        "categories": CATEGORY_INFO,
    }


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF_THRESHOLD),
    iou: float = Form(DEFAULT_IOU_THRESHOLD),
) -> Dict[str, Any]:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image type '{file.content_type}'. Allowed: {', '.join(ALLOWED_IMAGE_TYPES)}",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB limit.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")

    conf = max(0.05, min(0.95, conf))
    iou = max(0.1, min(0.95, iou))

    detector = get_detector()
    annotated, detections, inf_ms = await asyncio.to_thread(
        detector.detect_frame, frame, conf, iou, True
    )
    summary = detector.summarize_detections(detections)
    encoded = detector.encode_frame_base64(annotated)

    return {
        "model_mode": detector.model_mode,
        "inference_ms": round(inf_ms, 2),
        "fps_estimate": round(1000.0 / max(1.0, inf_ms), 1),
        "image_width": int(frame.shape[1]),
        "image_height": int(frame.shape[0]),
        "annotated_image": encoded,
        "detections": detections,
        "summary": summary,
    }


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(DEFAULT_CONF_THRESHOLD),
    iou: float = Form(DEFAULT_IOU_THRESHOLD),
    frame_stride: int = Form(2),
) -> Dict[str, Any]:
    if file.content_type not in ALLOWED_VIDEO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video type '{file.content_type}'. Allowed: {', '.join(ALLOWED_VIDEO_TYPES)}",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 100 MB limit.")

    video_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    input_path = OUTPUT_VIDEO_DIR / f"{video_id}_in{suffix}"
    output_path = OUTPUT_VIDEO_DIR / f"{video_id}_out.mp4"

    input_path.write_bytes(raw_bytes)

    conf = max(0.05, min(0.95, conf))
    iou = max(0.1, min(0.95, iou))
    frame_stride = max(1, min(10, frame_stride))

    detector = get_detector()
    try:
        stats = await asyncio.to_thread(
            detector.process_video, input_path, output_path, conf, iou, frame_stride
        )
    finally:
        if input_path.exists():
            input_path.unlink(missing_ok=True)

    return {
        "video_id": video_id,
        "video_url": f"/api/videos/{video_id}",
        "model_mode": detector.model_mode,
        **stats,
    }


@app.get("/api/videos/{video_id}")
async def get_processed_video(video_id: str) -> FileResponse:
    safe_id = "".join(ch for ch in video_id if ch.isalnum())
    video_path = OUTPUT_VIDEO_DIR / f"{safe_id}_out.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Processed video not found.")
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"waste_detected_{safe_id}.mp4",
    )


@app.websocket("/ws/camera")
async def camera_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    detector = get_detector()
    try:
        while True:
            raw_msg = await websocket.receive_text()
            payload = json.loads(raw_msg)
            image_data = payload.get("image", "")
            conf = float(payload.get("conf", DEFAULT_CONF_THRESHOLD))
            iou = float(payload.get("iou", DEFAULT_IOU_THRESHOLD))
            conf = max(0.05, min(0.95, conf))
            iou = max(0.1, min(0.95, iou))

            if "," in image_data:
                image_data = image_data.split(",", 1)[1]

            img_bytes = base64.b64decode(image_data)
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            annotated, detections, inf_ms = await asyncio.to_thread(
                detector.detect_frame, frame, conf, iou, True
            )
            summary = detector.summarize_detections(detections)
            encoded = detector.encode_frame_base64(annotated, quality=75)

            await websocket.send_json(
                {
                    "model_mode": detector.model_mode,
                    "inference_ms": round(inf_ms, 2),
                    "fps_estimate": round(1000.0 / max(1.0, inf_ms), 1),
                    "annotated_image": encoded,
                    "detections": detections,
                    "summary": summary,
                }
            )
    except WebSocketDisconnect:
        return


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
