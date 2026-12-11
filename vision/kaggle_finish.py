"""Morning step of the Kaggle retraining: download, compare, and swap only if better.

    python vision/kaggle_finish.py            # status, download, comparison (changes nothing)
    python vision/kaggle_finish.py --apply    # also swaps the metrics and publishes best.pt if it wins

The rule: the new model replaces the current one only if its val mAP50 is higher. When it wins,
--apply keeps the old metrics as results/vision_metrics_yolo11m_640.json, writes the new ones to
results/vision_metrics.json, and publishes best.pt as the GitHub release vision-yolo11m-1024.
The README, report and demo script are updated afterwards with the printed numbers.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "adamdaoudi04/vericlaim-vehide-full"
OUT = ROOT / "runs" / "vehide-1024"
CURRENT = ROOT / "results" / "vision_metrics.json"
OLD_COPY = ROOT / "results" / "vision_metrics_yolo11m_640.json"
TAG = "vision-yolo11m-1024"
KAGGLE = str(Path(sys.executable).parent / "kaggle")


def sh(*args: str, check: bool = True) -> str:
    return subprocess.run(args, check=check, capture_output=True, text=True).stdout.strip()


def main() -> int:
    apply = "--apply" in sys.argv
    status = sh(KAGGLE, "kernels", "status", KERNEL, check=False)
    print(status)
    if "COMPLETE" not in status:
        print("The run has not completed; nothing was changed. Log: https://www.kaggle.com/code/" + KERNEL)
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    sh(KAGGLE, "kernels", "output", KERNEL, "-p", str(OUT), "--force", check=False)
    found = list(OUT.rglob("vision_metrics.json"))
    if not found:
        print(f"No vision_metrics.json in the output ({OUT}); check the log on Kaggle.")
        return 1
    folder = found[0].parent
    new = json.loads(found[0].read_text())
    old = json.loads((OLD_COPY if OLD_COPY.exists() and json.loads(CURRENT.read_text()).get("imgsz") == 1024
                      else CURRENT).read_text())
    info = json.loads((folder / "run_info.json").read_text()) if (folder / "run_info.json").exists() else {}
    epochs = None
    if (folder / "results.csv").exists():
        epochs = len((folder / "results.csv").read_text().strip().splitlines()) - 1

    print(f"\n{'':28}{'current (640)':>15}{'Kaggle (1024)':>15}")
    for k in ("mAP50", "mAP50-95", "precision", "recall"):
        print(f"{k:28}{old[k]:>15.4f}{new[k]:>15.4f}")
    for k in old.get("per_class_mAP50", {}):
        print(f"  {k:26}{old['per_class_mAP50'][k]:>15.4f}{new['per_class_mAP50'].get(k, 0):>15.4f}")
    r_old, r_new = old.get("image_damage_recall", {}), new.get("image_damage_recall", {})
    if "conf>=0.20" in r_old and "conf>=0.20" in r_new:
        print(f"{'photos detected, conf>=0.20':28}{r_old['conf>=0.20']:>15.4f}{r_new['conf>=0.20']:>15.4f}")
    print(f"\nepochs run: {epochs}; wall time: {info.get('wall_hours')} h; val photos: {new.get('val_images')}")

    better = new["mAP50"] > old["mAP50"]
    print("\nVERDICT:", "the Kaggle model is better" if better else "keep the current model (mAP50 not higher)")
    if not better or not apply:
        if better:
            print("Run again with --apply to swap the metrics and publish the weights.")
        return 0

    if not OLD_COPY.exists():
        shutil.copy(CURRENT, OLD_COPY)
    new["epochs_run"] = epochs
    new["trained_on"] = "Kaggle 2x T4"
    CURRENT.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    notes = (f"YOLO11m fine-tuned on VehiDE at 1024 px ({epochs} epochs, Kaggle 2x T4). "
             f"Val mAP50 {new['mAP50']:.3f}, mAP50-95 {new['mAP50-95']:.3f} on the official split. "
             "Set VERICLAIM_VISION_WEIGHTS to the downloaded best.pt.")
    exists = subprocess.run(["gh", "release", "view", TAG], capture_output=True).returncode == 0
    if exists:
        sh("gh", "release", "upload", TAG, str(folder / "best.pt"), "--clobber")
    else:
        sh("gh", "release", "create", TAG, str(folder / "best.pt"), "--title", "Damage detector YOLO11m 1024 px",
           "--notes", notes)
    print(f"\nSwapped: results/vision_metrics.json updated, old metrics in {OLD_COPY.name}, release {TAG} published.")
    print(f"Local weights: {folder / 'best.pt'}  (set VERICLAIM_VISION_WEIGHTS to this path in .env)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
