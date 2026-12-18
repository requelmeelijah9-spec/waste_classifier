# Automated Waste Classification System Using YOLOv8

Real-time multi-class waste detection and sorting guidance application powered by **Ultralytics YOLOv8**, **FastAPI**, **OpenCV**, and an interactive **HTML5/JS** frontend.

## Features

- **6 Waste Categories**: `Biodegradable`, `Paper`, `Plastic`, `Cardboard`, `Metal`, `Glass` with contextual recycling/composting instructions.
- **3 Input Modalities**:
  - **Image Upload**: Static image detection (JPEG, PNG, WebP) with bounding boxes, confidence scores, and itemized bin guidance.
  - **Video Upload**: Frame-by-frame video detection (MP4, AVI, MOV, WebM), annotated MP4 export, and cumulative item statistics.
  - **Live Camera**: Browser webcam streaming over WebSocket (`/ws/camera`) with real-time bounding boxes, latency/FPS readout, and transient-memory-only processing.
- **Configurable Inference**: Client-side sliders for Confidence and NMS IoU thresholds.
- **Training & Evaluation Pipeline**: Ready-to-run `scripts/train.py` and `scripts/evaluate.py` with `data/dataset.yaml`.

## Quick Start

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the FastAPI server:
   ```powershell
   uvicorn app.main:app --host 127.0.0.1 --port 8010
   ```
3. Open `http://127.0.0.1:8010` in your browser.

> **Note**: If `weights/best.pt` (custom 6-class trained weights) is not present, the app automatically starts in **YOLOv8n COCO Demo Mode**, mapping recognized household/waste objects to the 6 waste streams. Place your trained 6-class `best.pt` in `weights/best.pt` to switch to **Custom 6-Class YOLOv8** mode automatically.

## Training & Benchmarking

Place your YOLO-formatted dataset in `data/waste_dataset/` (`images/{train,val,test}`, `labels/{train,val,test}`) and run:

```powershell
python scripts/train.py --model yolov8n.pt --epochs 50
python scripts/evaluate.py --weights weights/best.pt --split test
```
