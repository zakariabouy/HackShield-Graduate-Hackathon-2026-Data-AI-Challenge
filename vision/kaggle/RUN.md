# Kaggle retraining run (VehiDE, YOLO11m, 1024 px)

- Kernel: https://www.kaggle.com/code/adamdaoudi04/vericlaim-vehide-full (private)
- Started: Thursday 2026-12-10, 20:42 (UTC+0). Finished Friday 2026-12-11 about 03:40 (50 epochs, 6.94 h).
- Setup: Kaggle 2x Tesla T4 (DDP), YOLO11m from COCO weights, imgsz 1024, batch 16 (8 per GPU),
  50 epochs, patience 15, seed 0, official VehiDE split (11,621 train / 2,322 readable val photos,
  the same split as the current 640 px model).
- Smoke test (5% of the data, 1 epoch) passed: both GPUs used, 9.9 GB per GPU, about 10 min per
  full epoch (7 min training, 3 min validation).
- Rule: replace the current model (val mAP50 0.486) only if the new val mAP50 is higher.
- Morning: `python vision/kaggle_finish.py` (comparison only), then `--apply` if it wins.

## Result (applied)

| | YOLO11m 640 px (before) | YOLO11m 1024 px (now) |
| --- | ---: | ---: |
| mAP50 | 0.4863 | **0.4903** |
| mAP50-95 | 0.3134 | 0.3067 |
| Precision / recall | 0.5849 / 0.4686 | 0.5779 / 0.4824 |
| Photos detected, conf >= 0.20 | 93.7% | 94.0% |

mAP50 went up, so the 1024 px model replaced the 640 px one. The gain is small and mAP50-95
went down. Weights: GitHub release `vision-yolo11m-1024`
(`gh release download vision-yolo11m-1024 -D runs/vehide/weights`).
