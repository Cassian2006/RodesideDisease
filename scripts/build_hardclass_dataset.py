from __future__ import annotations

import shutil
from pathlib import Path


CLASS_NAMES = ["lmlj", "hbgdf", "hxlf", "zxlf", "jl", "kc", "ssf", "cz"]
BOOST_FACTORS = {
    1: 6,  # hbgdf
    5: 2,  # kc
    7: 4,  # cz
}


def classes_in_label(label_path: Path) -> set[int]:
    classes: set[int] = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            classes.add(int(line.split()[0]))
    return classes


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    source_root = Path("datasets/road_damage_yolo")
    target_root = Path("datasets/road_damage_yolo_hardboost")

    copy_tree(source_root, target_root)

    train_images = target_root / "images" / "train"
    train_labels = target_root / "labels" / "train"

    duplicated = {name: 0 for name in CLASS_NAMES}

    for label_path in sorted(train_labels.glob("*.txt")):
        present = classes_in_label(label_path)
        if not present:
            continue

        boost = max((BOOST_FACTORS.get(cls, 1) for cls in present), default=1)
        if boost <= 1:
            continue

        image_path = train_images / f"{label_path.stem}.jpg"
        if not image_path.exists():
            matches = list(train_images.glob(f"{label_path.stem}.*"))
            if not matches:
                continue
            image_path = matches[0]

        for idx in range(1, boost):
            new_stem = f"{label_path.stem}__boost{idx}"
            shutil.copy2(label_path, train_labels / f"{new_stem}.txt")
            shutil.copy2(image_path, train_images / f"{new_stem}{image_path.suffix}")

        for cls in present:
            if cls in BOOST_FACTORS:
                duplicated[CLASS_NAMES[cls]] += boost - 1

    yaml_path = target_root / "dataset.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8").replace(
        str(source_root.resolve().as_posix()),
        str(target_root.resolve().as_posix()),
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print(f"Created boosted dataset at {target_root}")
    for name in CLASS_NAMES:
        print(f"{name},{duplicated[name]}")


if __name__ == "__main__":
    main()
