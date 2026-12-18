"""Evaluate YOLOv8 waste classifier accuracy metrics and FPS throughput."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 waste classifier")
    parser.add_argument("--weights", type=str, default=str(BASE_DIR / "weights" / "best.pt"))
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data" / "dataset.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--benchmark-only", action="store_true", help="Run FPS/latency benchmark only")
    return parser.parse_args()


def benchmark_fps(model: YOLO, imgsz: int, runs: int = 50) -> None:
    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    # Warmup
    for _ in range(5):
        model.predict(dummy, imgsz=imgsz, verbose=False)

    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, verbose=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    fps = 1000.0 / max(1e-6, avg_ms)
    print(f"Latency (mean): {avg_ms:.2f} ms | P95: {p95_ms:.2f} ms | Throughput: {fps:.1f} FPS")


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Custom weights not found at {weights_path}; falling back to yolov8n.pt")
        weights = "yolov8n.pt"
    else:
        weights = str(weights_path)

    model = YOLO(weights)

    if not args.benchmark_only:
        metrics = model.val(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            plots=True,
            project=str(BASE_DIR / "runs"),
            name="eval",
        )
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        print(
            f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f} | "
            f"mAP@0.5: {metrics.box.map50:.4f} | mAP@0.5:0.95: {metrics.box.map:.4f}"
        )

    benchmark_fps(model, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
