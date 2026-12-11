"""Build and push the Kaggle kernel that retrains the VehiDE detector.

    python vision/kaggle/build.py smoke      # 5% of the data, 1 epoch: checks paths, split, GPUs, memory
    python vision/kaggle/build.py full       # the overnight run (YOLO11m, 1024 px, time budget)
    add --push to push it to Kaggle (needs the kaggle CLI and ~/.kaggle credentials)
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASET = "hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection"
COMMON = {"model": "yolo11m.pt", "imgsz": 1024, "device": "0,1", "batch": 16, "workers": 4, "patience": 15,
          "label": "yolo11m-1024"}
MODES = {
    "smoke": {**COMMON, "epochs": 1, "fraction": 0.05, "hours": 0.25},
    "full": {**COMMON, "epochs": 50, "fraction": 1.0, "hours": None},  # ~10 min/epoch on 2x T4 -> ~8.5 h
}


def build(mode: str, user: str) -> Path:
    cfg = MODES[mode]
    folder = HERE / "build" / mode
    folder.mkdir(parents=True, exist_ok=True)
    src = (HERE.parent / "train_vehide.py").read_text(encoding="utf-8")
    code = (HERE / "train_kaggle_template.py").read_text(encoding="utf-8")
    code = code.replace("__CONFIG__", repr(cfg)).replace("__SOURCE__", repr(src))
    (folder / "train_kaggle.py").write_text(code, encoding="utf-8")
    slug = f"vericlaim-vehide-{mode}"
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "train_kaggle.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


if __name__ == "__main__":
    mode = sys.argv[1]
    user = json.loads((Path.home() / ".kaggle" / "credentials.json").read_text())["username"]
    folder = build(mode, user)
    print("built", folder)
    if "--push" in sys.argv:
        kaggle = str(Path(sys.executable).parent / "kaggle")
        subprocess.run([kaggle, "kernels", "push", "-p", str(folder), "--accelerator", "NvidiaTeslaT4"], check=True)
