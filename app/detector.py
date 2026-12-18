"""YOLOv8 waste detection and annotation engine."""

from __future__ import annotations

import base64
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    BASE_DIR,
    CATEGORY_INFO,
    COCO_TO_WASTE_MAP,
    CUSTOM_WEIGHTS_PATH,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_WEIGHTS,
    WASTE_CLASSES,
)

os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

import cv2
import numpy as np
from ultralytics import YOLO


class WasteDetector:
    """Wraps Ultralytics YOLOv8 for image, video, and live-stream waste classification."""

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        if weights_path and Path(weights_path).exists():
            self.weights_source = str(weights_path)
            self.model_mode = "custom_6class"
        elif CUSTOM_WEIGHTS_PATH.exists():
            self.weights_source = str(CUSTOM_WEIGHTS_PATH)
            self.model_mode = "custom_6class"
        else:
            self.weights_source = DEFAULT_WEIGHTS
            self.model_mode = "coco_demo"

        self.model = YOLO(self.weights_source)
        self.class_names: Dict[int, str] = self.model.names

    def _map_label(self, raw_label: str) -> Optional[str]:
        """Map model class label to one of the 6 waste categories."""
        if self.model_mode == "custom_6class":
            # Match case-insensitively against the 6 defined classes
            for waste_cls in WASTE_CLASSES:
                if raw_label.strip().lower() == waste_cls.lower():
                    return waste_cls
            return raw_label

        # In COCO demo mode, map recognized household/waste items to the 6 classes
        return COCO_TO_WASTE_MAP.get(raw_label.lower())

    def detect_frame(
        self,
        frame: np.ndarray,
        conf: float = DEFAULT_CONF_THRESHOLD,
        iou: float = DEFAULT_IOU_THRESHOLD,
        annotate: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
        """Run YOLOv8 inference on a single BGR frame.

        Returns:
            (annotated_frame, detections_list, inference_ms)
        """
        t0 = time.perf_counter()
        results = self.model.predict(
            source=frame,
            conf=conf,
            iou=iou,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        annotated = frame.copy() if annotate else frame

        if not results:
            return annotated, detections, inference_ms

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return annotated, detections, inference_ms

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            raw_label = str(self.class_names.get(cls_id, cls_id))
            waste_category = self._map_label(raw_label)
            if waste_category is None:
                continue

            score = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]

            info = CATEGORY_INFO.get(
                waste_category,
                {
                    "handling": "Follow local waste sorting guidelines",
                    "bin_type": "General Sorting",
                    "color_hex": "#10b981",
                    "color_bgr": (129, 185, 16),
                    "recyclable": False,
                    "compostable": False,
                },
            )

            det = {
                "category": waste_category,
                "raw_label": raw_label,
                "confidence": round(score, 4),
                "bbox": [x1, y1, x2, y2],
                "handling": info["handling"],
                "bin_type": info["bin_type"],
                "color_hex": info["color_hex"],
                "recyclable": info["recyclable"],
                "compostable": info["compostable"],
            }
            detections.append(det)

            if annotate:
                self._draw_box(annotated, det, info["color_bgr"])

        return annotated, detections, inference_ms

    @staticmethod
    def _draw_box(
        image: np.ndarray,
        det: Dict[str, Any],
        color_bgr: Tuple[int, int, int],
    ) -> None:
        """Draw bounding box and readable label pill on BGR image."""
        x1, y1, x2, y2 = det["bbox"]
        label = f"{det['category']} {det['confidence'] * 100:.0f}%"

        cv2.rectangle(image, (x1, y1), (x2, y2), color_bgr, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        pill_y1 = max(0, y1 - text_h - baseline - 8)
        pill_y2 = max(text_h + baseline + 8, y1)
        cv2.rectangle(
            image,
            (x1, pill_y1),
            (x1 + text_w + 10, pill_y2),
            color_bgr,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 5, pill_y2 - baseline - 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    @staticmethod
    def summarize_detections(detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate counts and unique disposal instructions for a list of detections."""
        counts = Counter(d["category"] for d in detections)
        guidelines: List[Dict[str, Any]] = []
        for cat, count in counts.most_common():
            info = CATEGORY_INFO.get(cat, {})
            guidelines.append(
                {
                    "category": cat,
                    "count": count,
                    "bin_type": info.get("bin_type", "Sorting Bin"),
                    "handling": info.get("handling", "Sort per local rules"),
                    "color_hex": info.get("color_hex", "#10b981"),
                }
            )
        return {
            "total_items": len(detections),
            "counts": dict(counts),
            "guidelines": guidelines,
        }

    @staticmethod
    def encode_frame_base64(frame: np.ndarray, quality: int = 85) -> str:
        """Encode a BGR numpy frame as a base64 JPEG data URL."""
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise ValueError("Failed to encode frame as JPEG")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def process_video(
        self,
        input_path: Path,
        output_path: Path,
        conf: float = DEFAULT_CONF_THRESHOLD,
        iou: float = DEFAULT_IOU_THRESHOLD,
        frame_stride: int = 1,
    ) -> Dict[str, Any]:
        """Process a video file frame-by-frame and write an annotated MP4."""
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialize OpenCV VideoWriter")

        cumulative_counts: Counter[str] = Counter()
        total_inference_ms = 0.0
        processed_frames = 0
        last_detections: List[Dict[str, Any]] = []

        t_start = time.perf_counter()
        try:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % max(1, frame_stride) == 0:
                    annotated, dets, inf_ms = self.detect_frame(
                        frame, conf=conf, iou=iou, annotate=True
                    )
                    total_inference_ms += inf_ms
                    processed_frames += 1
                    last_detections = dets
                    for d in dets:
                        cumulative_counts[d["category"]] += 1
                else:
                    annotated = frame.copy()
                    for d in last_detections:
                        info = CATEGORY_INFO.get(d["category"], {})
                        self._draw_box(annotated, d, info.get("color_bgr", (129, 185, 16)))

                writer.write(annotated)
                frame_idx += 1
        finally:
            cap.release()
            writer.release()

        wall_seconds = max(1e-6, time.perf_counter() - t_start)
        avg_inf_ms = total_inference_ms / max(1, processed_frames)

        guidelines = []
        for cat, count in cumulative_counts.most_common():
            info = CATEGORY_INFO.get(cat, {})
            guidelines.append(
                {
                    "category": cat,
                    "detections": count,
                    "bin_type": info.get("bin_type", "Sorting Bin"),
                    "handling": info.get("handling", "Sort per local rules"),
                    "color_hex": info.get("color_hex", "#10b981"),
                }
            )

        return {
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "source_fps": round(fps, 2),
            "processing_fps": round(processed_frames / wall_seconds, 2),
            "avg_inference_ms": round(avg_inf_ms, 2),
            "total_detections": sum(cumulative_counts.values()),
            "counts": dict(cumulative_counts),
            "guidelines": guidelines,
        }
