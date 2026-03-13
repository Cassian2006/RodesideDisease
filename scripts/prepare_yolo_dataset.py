from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


CLASS_NAMES = ["lmlj", "hbgdf", "hxlf", "zxlf", "jl", "kc", "ssf", "cz"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert VOC XML annotations to YOLO dataset.")
    parser.add_argument("--source-root", type=Path, default=Path.cwd() / "训练集")
    parser.add_argument("--output-root", type=Path, default=Path("datasets/road_damage_yolo"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ensure_dirs(output_root: Path) -> None:
    for split in ("train", "val"):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def convert_box(size: tuple[int, int], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    width, height = size
    xmin, ymin, xmax, ymax = box
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return x_center, y_center, box_width, box_height


def parse_xml(xml_path: Path) -> tuple[str, int, int, list[str]]:
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    lines: list[str] = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in CLASS_TO_ID:
            raise ValueError(f"Unknown class '{name}' in {xml_path}")

        xmin = float(obj.findtext("bndbox/xmin"))
        ymin = float(obj.findtext("bndbox/ymin"))
        xmax = float(obj.findtext("bndbox/xmax"))
        ymax = float(obj.findtext("bndbox/ymax"))

        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            raise ValueError(f"Invalid bbox in {xml_path}: {(xmin, ymin, xmax, ymax)} vs {(width, height)}")

        x_center, y_center, box_width, box_height = convert_box((width, height), (xmin, ymin, xmax, ymax))
        lines.append(
            f"{CLASS_TO_ID[name]} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )

    return filename, width, height, lines


def find_image(images_dir: Path, xml_stem: str, filename: str) -> Path:
    for stem in (xml_stem, Path(filename).stem):
        for ext in IMAGE_EXTS:
            candidate = images_dir / f"{stem}{ext}"
            if candidate.exists():
                return candidate

    candidate = images_dir / filename
    if candidate.exists():
        return candidate

    raise FileNotFoundError(f"Image not found for xml={xml_stem}, filename={filename}")


def main() -> None:
    args = parse_args()
    source_root = args.source_root
    images_dir = source_root / "images"
    ann_dir = source_root / "annotation"
    output_root = args.output_root

    if not images_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(f"Missing source directories under {source_root}")

    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in {ann_dir}")

    if output_root.exists():
        shutil.rmtree(output_root)
    ensure_dirs(output_root)

    rng = random.Random(args.seed)
    stems = [path.stem for path in xml_files]
    rng.shuffle(stems)
    val_count = max(1, int(len(stems) * args.val_ratio))
    val_stems = set(stems[:val_count])

    train_count = 0
    val_count_actual = 0
    skipped_missing_images: list[str] = []

    for xml_path in xml_files:
        filename, _, _, label_lines = parse_xml(xml_path)
        try:
            image_path = find_image(images_dir, xml_path.stem, filename)
        except FileNotFoundError:
            skipped_missing_images.append(filename)
            continue
        split = "val" if xml_path.stem in val_stems else "train"

        image_out = output_root / "images" / split / image_path.name
        label_out = output_root / "labels" / split / f"{xml_path.stem}.txt"

        shutil.copy2(image_path, image_out)
        label_out.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

        if split == "train":
            train_count += 1
        else:
            val_count_actual += 1

    yaml_text = "\n".join(
        [
            f"path: {output_root.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "",
            f"names: {CLASS_NAMES}",
            "",
        ]
    )
    (output_root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    print(f"Prepared dataset at {output_root}")
    print(f"train images: {train_count}")
    print(f"val images: {val_count_actual}")
    print(f"classes: {CLASS_NAMES}")
    print(f"skipped missing images: {len(skipped_missing_images)}")
    if skipped_missing_images:
        sample = ", ".join(skipped_missing_images[:10])
        print(f"sample skipped: {sample}")


if __name__ == "__main__":
    main()
