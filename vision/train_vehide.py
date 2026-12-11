"""Train the damage detector used by the image agent, on VehiDE (Kaggle, Apache 2.0).

Steps (run on a machine with a GPU, or Apple Silicon with --device mps):

    pip install -r requirements-vision.txt
    kaggle datasets download -d hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection -p data/vehide --unzip
    python vision/train_vehide.py convert --root data/vehide            # VIA json -> YOLO labels
    python vision/train_vehide.py train --epochs 30 --imgsz 640 --device 0   # or --device mps / cpu
    python vision/train_vehide.py evaluate --weights runs/vehide/weights/best.pt

Then point the pipeline at the weights (in your local .env):
    VERICLAIM_VISION_WEIGHTS=runs/vehide/weights/best.pt

The converter is defensive about the annotation layout because VehiDE releases differ:
it accepts both the VehiDE style (``regions: [{all_x, all_y, class}]``) and standard VIA
(``regions: [{shape_attributes: {all_points_x, ...}, region_attributes: {...}}]``).
Images and labels stay under data/vehide/ (git-ignored). Metrics go to results/vision_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["mat_bo_phan", "rach", "mop_lom", "thung", "vo_kinh", "be_den", "tray_son"]
ENGLISH = ["missing_part", "tear", "dent", "puncture", "broken_glass", "broken_light", "scratch"]


def _regions(entry):
    regs = entry.get("regions", [])
    if isinstance(regs, dict):
        regs = list(regs.values())
    for r in regs:
        if "all_x" in r:
            xs, ys, cls = r["all_x"], r["all_y"], r.get("class")
        else:
            sa, ra = r.get("shape_attributes", {}), r.get("region_attributes", {})
            if "all_points_x" in sa:
                xs, ys = sa["all_points_x"], sa["all_points_y"]
            elif sa.get("name") == "rect":
                x, y, w, h = sa["x"], sa["y"], sa["width"], sa["height"]
                xs, ys = [x, x + w], [y, y + h]
            else:
                continue
            cls = ra.get("class") or ra.get("name") or next(iter(ra.values()), None)
        if xs and ys and cls:
            yield str(cls).strip(), xs, ys


def _find(root: Path, pattern: str) -> list[Path]:
    return sorted(p for p in root.rglob(pattern) if p.is_file())


def convert(root: Path, out: Path, val_ratio: float = 0.1, seed: int = 0) -> None:
    from PIL import Image

    anns = _find(root, "*.json")
    if not anns:
        raise SystemExit(f"no annotation json under {root}")
    images = {p.name: p for ext in ("*.jpg", "*.jpeg", "*.png") for p in _find(root, ext)}
    print(f"found {len(anns)} annotation files and {len(images)} images")
    if out.exists():
        shutil.rmtree(out)
    stats, skipped = Counter(), 0
    entries = []
    for ann in anns:
        data = json.loads(ann.read_text(encoding="utf-8"))
        items = data.get("_via_img_metadata", data) if isinstance(data, dict) else {}
        split = "val" if any(k in ann.name.lower() for k in ("val", "test")) else "train"
        for key, entry in items.items():
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("filename") or key
            if name in images:
                entries.append((split, images[name], list(_regions(entry))))
    if not any(s == "val" for s, _, _ in entries):  # no official val file -> random split
        random.Random(seed).shuffle(entries)
        cut = int(len(entries) * val_ratio)
        entries = [("val" if i < cut else "train", p, r) for i, (_, p, r) in enumerate(entries)]
    for split, img_path, regions in entries:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        with Image.open(img_path) as im:
            w, h = im.size
        lines = []
        for cls, xs, ys in regions:
            if cls not in CLASSES:
                skipped += 1
                continue
            stats[cls] += 1
            x1, x2 = max(0, min(xs)), min(w, max(xs))
            y1, y2 = max(0, min(ys)), min(h, max(ys))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{CLASSES.index(cls)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        dst = out / "images" / split / img_path.name
        if not dst.exists():
            try:
                dst.symlink_to(img_path.resolve())
            except OSError:
                shutil.copy(img_path, dst)
        (out / "labels" / split / (img_path.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    counts = Counter(s for s, _, _ in entries)
    print(f"converted: {dict(counts)} images; instances per class: {dict(stats)}; skipped regions: {skipped}")


def train(data: Path, model: str, epochs: int, imgsz: int, device: str, fraction: float,
          workers: int = 2, batch: int = 16, name: str = "vehide", patience: int = 8,
          hours: float | None = None) -> None:
    from ultralytics import YOLO

    extra = {"time": hours} if hours else {}  # a time budget overrides epochs and fits the LR schedule to it
    YOLO(model).train(data=str(data), epochs=epochs, imgsz=imgsz, device=device, fraction=fraction,
                      project=str(ROOT / "runs"), name=name, exist_ok=True, patience=patience, seed=0,
                      workers=workers, batch=batch, **extra)  # few workers: VehiDE photos are large, 16 GB RAM is tight


def evaluate(weights: Path, data: Path, device: str, name: str = "yolo11n", imgsz: int = 640,
             out_path: Path | None = None) -> None:
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data), split="val", device=device, imgsz=imgsz)
    per_class = {ENGLISH[i]: round(float(m.box.maps[i]), 4) for i in range(len(CLASSES))}
    out = {"mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
           "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
           "per_class_mAP50": {ENGLISH[int(c)]: round(float(a), 4)
                               for c, a in zip(m.box.ap_class_index, m.box.ap50)},
           "per_class_mAP50-95": per_class,
           "model": name, "weights": weights.name, "imgsz": imgsz}
    # Image-level signal the claim pipeline actually uses: "is any damage detected?".
    # Every VehiDE image shows damage, so these are recall figures only. The pipeline's
    # threshold is DETECT_CONF in vericlaim/agents/image_agent.py (0.20).
    imgs = sorted((data.parent / "images" / "val").glob("*"))
    if imgs:
        model, best, unreadable = YOLO(str(weights)), [], 0
        for p in imgs:
            try:
                res = model(str(p), conf=0.05, device=device, imgsz=imgsz, verbose=False)
            except OSError:
                res = []
            if not res:  # a few VehiDE files are truncated
                unreadable += 1
                continue
            best.append(max((float(c) for c in res[0].boxes.conf), default=0.0))
        out["image_damage_recall"] = {f"conf>={t:.2f}": round(sum(b >= t for b in best) / len(best), 4)
                                      for t in (0.10, 0.20, 0.35, 0.50)}
        out["val_images"] = len(best)
        out["unreadable_val_images"] = unreadable
    out_path = out_path or ROOT / "results/vision_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--root", type=Path, default=ROOT / "data/vehide")
    c.add_argument("--out", type=Path, default=ROOT / "data/vehide/yolo")
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, default=ROOT / "data/vehide/yolo/data.yaml")
    t.add_argument("--model", default="yolo11n.pt")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--device", default="0")
    t.add_argument("--fraction", type=float, default=1.0, help="use <1.0 for a quick run on a subset")
    t.add_argument("--workers", type=int, default=2, help="data-loader processes; raise if you have plenty of RAM")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--name", default="vehide", help="run directory under runs/")
    t.add_argument("--patience", type=int, default=8)
    t.add_argument("--hours", type=float, default=None, help="time budget; training ends cleanly within it")
    e = sub.add_parser("evaluate")
    e.add_argument("--weights", type=Path, default=ROOT / "runs/vehide/weights/best.pt")
    e.add_argument("--data", type=Path, default=ROOT / "data/vehide/yolo/data.yaml")
    e.add_argument("--device", default="0")
    e.add_argument("--model-name", default="yolo11n", help="architecture label written to the metrics file")
    e.add_argument("--imgsz", type=int, default=640)
    e.add_argument("--out", type=Path, default=None, help="metrics file (default results/vision_metrics.json)")
    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.root, a.out)
    elif a.cmd == "train":
        train(a.data, a.model, a.epochs, a.imgsz, a.device, a.fraction, a.workers, a.batch, a.name, a.patience, a.hours)
    else:
        evaluate(a.weights, a.data, a.device, a.model_name, a.imgsz, a.out)
