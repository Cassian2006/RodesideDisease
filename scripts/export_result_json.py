from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


CLASS_NAMES = ["lmlj", "hbgdf", "hxlf", "zxlf", "jl", "kc", "ssf", "cz"]
CZ_CLASS_ID = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO predictions to competition result.json.")
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/weights/road_yolov8n_hardboost_e20_best.pt",
    )
    parser.add_argument("--test-dir", type=Path, default=Path("测试集"))
    parser.add_argument("--output", type=Path, default=Path("result.json"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--tile-size", type=int, default=1280)
    parser.add_argument("--tile-stride", type=int, default=960)
    parser.add_argument("--cz-conf", type=float, default=0.12)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-6)


def nms(detections: list[dict], iou_thr: float) -> list[dict]:
    detections = sorted(detections, key=lambda item: item["score"], reverse=True)
    kept: list[dict] = []
    while detections:
        current = detections.pop(0)
        kept.append(current)
        detections = [
            item
            for item in detections
            if item["category"] != current["category"] or iou_xyxy(item["bbox"], current["bbox"]) < iou_thr
        ]
    return kept


def clip_box(box: list[float], width: int, height: int) -> list[float] | None:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(x1, width - 1))
    y1 = max(0.0, min(y1, height - 1))
    x2 = max(0.0, min(x2, width - 1))
    y2 = max(0.0, min(y2, height - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def ultralytics_boxes(result) -> list[dict]:
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = boxes.xyxy.cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    cls = boxes.cls.cpu().tolist()
    output = []
    for box, score, cls_id in zip(xyxy, conf, cls):
        output.append(
            {
                "category": CLASS_NAMES[int(cls_id)],
                "bbox": [float(v) for v in box],
                "score": float(score),
            }
        )
    return output


def tile_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, max(length - tile_size, 0) + 1, stride))
    if positions[-1] != length - tile_size:
        positions.append(length - tile_size)
    return positions


def run_full_image(model: YOLO, image_path: Path, imgsz: int, conf: float, iou: float, device: str) -> list[dict]:
    result = model.predict(
        source=str(image_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )[0]
    return ultralytics_boxes(result)


def run_cz_tiles(
    model: YOLO,
    image_path: Path,
    tile_size: int,
    tile_stride: int,
    conf: float,
    iou: float,
    device: str,
) -> list[dict]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {image_path}")

    height, width = image.shape[:2]
    detections: list[dict] = []
    for top in tile_positions(height, tile_size, tile_stride):
        for left in tile_positions(width, tile_size, tile_stride):
            crop = image[top : min(top + tile_size, height), left : min(left + tile_size, width)]
            result = model.predict(
                source=crop,
                imgsz=tile_size,
                conf=conf,
                iou=iou,
                device=device,
                verbose=False,
            )[0]
            for det in ultralytics_boxes(result):
                if det["category"] != "cz":
                    continue
                box = det["bbox"]
                det["bbox"] = [box[0] + left, box[1] + top, box[2] + left, box[3] + top]
                detections.append(det)
    return detections


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    image_paths = sorted(args.test_dir.glob("*.jpg"))
    if args.limit > 0:
        image_paths = image_paths[: args.limit]
    results: dict[str, list[dict]] = {}

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]

        detections = run_full_image(model, image_path, args.imgsz, args.conf, args.iou, args.device)
        detections.extend(
            run_cz_tiles(
                model,
                image_path,
                args.tile_size,
                args.tile_stride,
                args.cz_conf,
                args.iou,
                args.device,
            )
        )

        cleaned: list[dict] = []
        for det in detections:
            clipped = clip_box(det["bbox"], width, height)
            if clipped is None:
                continue
            cleaned.append(
                {
                    "category": det["category"],
                    "bbox": clipped,
                    "score": round(det["score"], 4),
                }
            )

        results[image_path.name] = nms(cleaned, args.iou)

    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved predictions to {args.output}")
    print(f"images: {len(results)}")


if __name__ == "__main__":
    main()
