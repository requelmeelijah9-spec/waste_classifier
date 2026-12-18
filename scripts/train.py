"""Fine-tune YOLOv8n or YOLOv8s on the 6-class waste classification dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 waste classifier")
    parser.add_argument("--data", type=str, default=str(BASE_DIR / "data" / "dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolov8n.pt", choices=["yolov8n.pt", "yolov8s.pt"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--name", type=str, default="waste_yolov8")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    device = None if args.device == "auto" else args.device

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(BASE_DIR / "runs"),
        name=args.name,
        # Preprocessing & augmentations specified in proposal Section 5
        mosaic=1.0,
        fliplr=0.5,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        patience=15,
        plots=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    target_pt = BASE_DIR / "weights" / "best.pt"
    target_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, target_pt)
        print(f"Copied best weights to {target_pt}")
    else:
        print(f"Training complete. Best weights not found at {best_pt}")


if __name__ == "__main__":
    main()
