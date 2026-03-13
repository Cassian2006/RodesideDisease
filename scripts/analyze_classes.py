from __future__ import annotations

from collections import Counter
from pathlib import Path

from ultralytics import YOLO


CLASS_NAMES = ["lmlj", "hbgdf", "hxlf", "zxlf", "jl", "kc", "ssf", "cz"]


def count_labels(labels_dir: Path) -> Counter[int]:
    counter: Counter[int] = Counter()
    for label_path in labels_dir.glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls = int(line.split()[0])
            counter[cls] += 1
    return counter


def main() -> None:
    train_counts = count_labels(Path("datasets/road_damage_yolo/labels/train"))
    val_counts = count_labels(Path("datasets/road_damage_yolo/labels/val"))

    print("class_counts")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"{idx},{name},train={train_counts[idx]},val={val_counts[idx]}")

    model = YOLO("runs/detect/runs/road_yolov8n_stage3_e20/weights/best.pt")
    metrics = model.val(
        data="datasets/road_damage_yolo/dataset.yaml",
        split="val",
        imgsz=960,
        batch=8,
        device=0,
        workers=4,
        plots=False,
    )

    print("per_class_metrics")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"{idx},{name},map50={metrics.box.all_ap[idx, 0]:.6f},map50_95={metrics.box.maps[idx]:.6f}")

    print("overall")
    print(f"precision={metrics.box.mp:.6f}")
    print(f"recall={metrics.box.mr:.6f}")
    print(f"map50={metrics.box.map50:.6f}")
    print(f"map50_95={metrics.box.map:.6f}")


if __name__ == "__main__":
    main()
