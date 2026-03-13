# AGENTS.md

## Logging Rule
- Append a timestamped record for every meaningful operation performed in this workspace.
- Use local time in `YYYY-MM-DD HH:MM:SS +08:00` format.
- Record actions concretely: inspection, code edits, training runs, evaluations, git operations, and outcomes.

## Operation Log
- 2026-03-13 10:51:56 +08:00 | Initialized `AGENTS.md` logging. Summarized prior work completed earlier on 2026-03-13: parsed `instruction.md`, converted VOC XML annotations into YOLO format, created training scripts, installed `ultralytics`, fixed PyTorch environment issues, trained multiple YOLOv8n stages, analyzed class imbalance, built a hard-class oversampled dataset, and reached current best validation `mAP@0.5` of `0.59034` with `runs/detect/runs/road_yolov8n_hardboost_e20/weights/best.pt`.
- 2026-03-13 10:51:56 +08:00 | Planned repository bootstrap for remote submission: create ignore rules, collect the current best weight into a stable artifact path, initialize git, commit, and attempt to push to `https://github.com/Cassian2006/RodesideDisease`.
- 2026-03-13 10:53:17 +08:00 | Added `.gitignore` to exclude raw datasets, training runs, Python cache files, and temporary downloaded checkpoints from version control.
- 2026-03-13 10:53:17 +08:00 | Created `artifacts/BEST_MODEL.md` and copied the current best checkpoint to `artifacts/weights/road_yolov8n_hardboost_e20_best.pt`. Copied evaluation outputs to `artifacts/metrics/`, including aggregate run metrics and class analysis files.
- 2026-03-13 10:53:17 +08:00 | Initialized a new local git repository on branch `main`, configured local git identity as `Codex <codex@local>`, and added remote `origin` pointing to `https://github.com/Cassian2006/RodesideDisease.git`.
- 2026-03-13 10:53:42 +08:00 | Staged the repository contents selected for submission and created the first git commit: `Initial training baseline with best weights` (`ff297a5`).
- 2026-03-13 10:55:17 +08:00 | Created the follow-up commit `Update AGENTS operation log` (`370954f`) and pushed local branch `main` to remote `origin`. Remote repository `Cassian2006/RodesideDisease` now contains the initial baseline code, logs, metrics, and current best weight artifact.
