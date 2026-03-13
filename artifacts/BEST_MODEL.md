# Best Model Snapshot

- Timestamp: `2026-03-13 10:51:56 +08:00`
- Source run: `runs/detect/runs/road_yolov8n_hardboost_e20`
- Best validation `mAP@0.5`: `0.59034`
- Best validation `mAP@0.5:0.95`: `0.31540`
- Precision: `0.64446`
- Recall: `0.52548`
- Weight file: `artifacts/weights/road_yolov8n_hardboost_e20_best.pt`

## Notes
- This model was trained from the earlier best YOLOv8n checkpoint and then fine-tuned on an oversampled dataset emphasizing `hbgdf`, `kc`, and `cz`.
- Per-class follow-up showed `hbgdf` improved, `kc` stayed roughly flat, and `cz` remains the main bottleneck.
