from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO on the road damage dataset.")
    parser.add_argument("--data", type=Path, default=Path("datasets/road_damage_yolo/dataset.yaml"))
    parser.add_argument("--model", type=str, default="yolov8n.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=str, default="runs")
    parser.add_argument("--name", type=str, default="road_yolov8n_scratch")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        resume=args.resume,
        pretrained=False,
        amp=False,
        close_mosaic=10,
        degrees=0.0,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        translate=0.05,
        scale=0.3,
        mixup=0.0,
        copy_paste=0.0,
        plots=True,
    )


if __name__ == "__main__":
    main()
