from __future__ import annotations

import math
import shutil
from pathlib import Path

import cv2


CZ_CLASS_ID = 7
MIN_CROP_SIZE = 960
MARGIN_RATIO = 0.6


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def parse_label_line(line: str) -> tuple[int, float, float, float, float]:
    cls, x, y, w, h = line.split()
    return int(cls), float(x), float(y), float(w), float(h)


def load_labels(label_path: Path, image_w: int, image_h: int) -> list[tuple[int, float, float, float, float]]:
    labels: list[tuple[int, float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = parse_label_line(line)
        x1 = (x - w / 2.0) * image_w
        y1 = (y - h / 2.0) * image_h
        x2 = (x + w / 2.0) * image_w
        y2 = (y + h / 2.0) * image_h
        labels.append((cls, x1, y1, x2, y2))
    return labels


def clamp_crop(x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int) -> tuple[int, int, int, int]:
    crop_w = max(MIN_CROP_SIZE, int(math.ceil(x2 - x1)))
    crop_h = max(MIN_CROP_SIZE, int(math.ceil(y2 - y1)))

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    left = int(round(cx - crop_w / 2.0))
    top = int(round(cy - crop_h / 2.0))
    left = max(0, min(left, max(0, image_w - crop_w)))
    top = max(0, min(top, max(0, image_h - crop_h)))
    right = min(image_w, left + crop_w)
    bottom = min(image_h, top + crop_h)
    return left, top, right, bottom


def intersection_ratio(box: tuple[float, float, float, float], crop: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = box
    cx1, cy1, cx2, cy2 = crop
    ix1 = max(x1, cx1)
    iy1 = max(y1, cy1)
    ix2 = min(x2, cx2)
    iy2 = min(y2, cy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area = (x2 - x1) * (y2 - y1)
    return inter / max(area, 1e-6)


def relabel_for_crop(
    labels: list[tuple[int, float, float, float, float]],
    crop: tuple[int, int, int, int],
) -> list[str]:
    cx1, cy1, cx2, cy2 = crop
    crop_w = cx2 - cx1
    crop_h = cy2 - cy1
    output: list[str] = []

    for cls, x1, y1, x2, y2 in labels:
        if intersection_ratio((x1, y1, x2, y2), crop) < 0.5:
            continue

        nx1 = max(x1, cx1) - cx1
        ny1 = max(y1, cy1) - cy1
        nx2 = min(x2, cx2) - cx1
        ny2 = min(y2, cy2) - cy1
        if nx2 <= nx1 or ny2 <= ny1:
            continue

        xc = ((nx1 + nx2) / 2.0) / crop_w
        yc = ((ny1 + ny2) / 2.0) / crop_h
        bw = (nx2 - nx1) / crop_w
        bh = (ny2 - ny1) / crop_h
        output.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return output


def main() -> None:
    source_root = Path("datasets/road_damage_yolo_hardboost")
    target_root = Path("datasets/road_damage_yolo_czfocus")
    copy_tree(source_root, target_root)

    train_images = target_root / "images" / "train"
    train_labels = target_root / "labels" / "train"

    created = 0

    for label_path in sorted(train_labels.glob("*.txt")):
        image_candidates = list(train_images.glob(f"{label_path.stem}.*"))
        if not image_candidates:
            continue
        image_path = image_candidates[0]
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        image_h, image_w = image.shape[:2]
        labels = load_labels(label_path, image_w, image_h)
        cz_boxes = [box for box in labels if box[0] == CZ_CLASS_ID]
        if not cz_boxes:
            continue

        for idx, (_, x1, y1, x2, y2) in enumerate(cz_boxes, start=1):
            margin_x = (x2 - x1) * MARGIN_RATIO
            margin_y = (y2 - y1) * MARGIN_RATIO
            crop = clamp_crop(x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y, image_w, image_h)
            crop_labels = relabel_for_crop(labels, crop)
            if not any(line.startswith(f"{CZ_CLASS_ID} ") for line in crop_labels):
                continue

            cx1, cy1, cx2, cy2 = crop
            crop_image = image[cy1:cy2, cx1:cx2]
            new_stem = f"{label_path.stem}__czcrop{idx}"
            cv2.imwrite(str(train_images / f"{new_stem}{image_path.suffix}"), crop_image)
            (train_labels / f"{new_stem}.txt").write_text("\n".join(crop_labels) + "\n", encoding="utf-8")
            created += 1

    yaml_path = target_root / "dataset.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8").replace(
        str(source_root.resolve().as_posix()),
        str(target_root.resolve().as_posix()),
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print(f"Created cz-focus dataset at {target_root}")
    print(f"cz crops added: {created}")


if __name__ == "__main__":
    main()
