"""Build the PDF report: docs/report/REPORT.md -> deliverables/VeriClaim_Outliers_Report.pdf

Team names and emails are NOT stored in git. Put them in docs/report/team.local.md
(git-ignored), as a Markdown table; it replaces {{TEAM_TABLE}} in the report.
Vision metrics are read from results/vision_metrics.json when it exists.

Needs pandoc, plus Microsoft Edge or Chrome for HTML -> PDF.

    python docs/report/build_report.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT_DIR = ROOT / "deliverables"
PDF = OUT_DIR / "VeriClaim_Outliers_Report.pdf"

CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.45;
       max-width: 46em; margin: 0 auto; color: #1a1a1a; }
h1 { font-size: 15pt; color: #00008f; border-bottom: 2px solid #00008f; padding-bottom: 2px;
     margin-top: 1.4em; }
h2 { font-size: 12pt; color: #00008f; margin-top: 1.1em; }
header h1.title { font-size: 20pt; border: none; text-align: center; margin-bottom: 0; }
header p.subtitle { text-align: center; color: #555; margin-top: 4px; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 9.5pt; width: 100%; }
th, td { border: 1px solid #c8c8d8; padding: 3px 7px; vertical-align: top; }
th { background: #eef0f8; }
pre { background: #f5f6fa; padding: 8px; font-size: 8.5pt; line-height: 1.25;
      overflow-x: hidden; white-space: pre; }
code { font-size: 9pt; }
img { display: block; margin: 0.6em auto; }
@page { size: A4; margin: 16mm 14mm; }
"""


def vision_section() -> str:
    path = ROOT / "results" / "vision_metrics.json"
    head = "## 7.6 Vision model (VehiDE)\n\n"
    if not path.exists():
        return head + "*Training results not available: run `python vision/train_vehide.py evaluate`.*\n"
    m = json.loads(path.read_text(encoding="utf-8"))
    rec = m.get("image_damage_recall", {})
    lines = [
        f"A {m.get('model', 'YOLO')} detector{' (' + str(m['imgsz']) + ' px)' if m.get('imgsz') else ''} fine-tuned on VehiDE (7 damage classes, official "
        f"train/validation split), evaluated on {m.get('val_images', 'the')} validation photos.", "",
        "| Metric | Value |", "| --- | ---: |",
        f"| mAP50 | {m['mAP50']:.3f} |", f"| mAP50-95 | {m['mAP50-95']:.3f} |",
        f"| Box precision | {m['precision']:.3f} |", f"| Box recall | {m['recall']:.3f} |",
    ]
    for k, v in rec.items():
        lines.append(f"| Damaged photos with at least one detection, {k.replace('>=', ' of at least ')} | {v:.1%} |")
    lines += ["", "| Class | mAP50 | mAP50-95 |", "| --- | ---: | ---: |"]
    for cls, v in m.get("per_class_mAP50", {}).items():
        lines.append(f"| {cls.replace('_', ' ')} | {v:.3f} | {m['per_class_mAP50-95'].get(cls, 0):.3f} |")
    base = ROOT / "results" / "vision_metrics_yolo11n.json"
    mid = ROOT / "results" / "vision_metrics_yolo11m_640.json"
    if base.exists() and mid.exists() and m.get("imgsz") == 1024:
        b = json.loads(base.read_text(encoding="utf-8"))
        c = json.loads(mid.read_text(encoding="utf-8"))
        key = "conf>=0.20"
        lines += ["", "| Model | mAP50 | mAP50-95 | Box precision / recall | Photos detected, conf ≥ 0.20 |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name, x in (("YOLO11n, 640 px, 30 epochs", b), ("YOLO11m, 640 px, 50 epochs", c),
                        (f"**YOLO11m, 1024 px, {m.get('epochs_run', 50)} epochs (in use)**", m)):
            lines.append(f"| {name} | {x['mAP50']:.3f} | {x['mAP50-95']:.3f} | {x['precision']:.3f} / {x['recall']:.3f} "
                         f"| {x['image_damage_recall'][key]:.1%} |")
        lines += ["", "**Three models were trained.** YOLO11n and then YOLO11m at 640 px on a laptop GPU; YOLO11m "
                      "replaced YOLO11n and every class improved. YOLO11m was then retrained at 1024 px on "
                      f"{m.get('trained_on', 'Kaggle').replace('2x', '2×')} to help with small damage. The rule fixed in advance was to "
                      f"swap it in only if val mAP50 went up: it went from {c['mAP50']:.3f} to {m['mAP50']:.3f}. The gain "
                      f"is small: mAP50-95 moved from {c['mAP50-95']:.3f} to {m['mAP50-95']:.3f} and box precision went "
                      "down slightly, while box recall went up. Dents, tears and scratches remain the weak classes, as in "
                      "the CarDD study [3]."]
    elif base.exists() and m.get("model") != "yolo11n":
        b = json.loads(base.read_text(encoding="utf-8"))
        key = "conf>=0.20"
        lines += ["", f"**Two models were trained.** YOLO11n for 30 epochs reached mAP50 {b['mAP50']:.3f} and found damage on "
                      f"{b['image_damage_recall'][key]:.1%} of damaged photos at the pipeline threshold. YOLO11m for 50 epochs "
                      f"reaches {m['mAP50']:.3f} and {rec[key]:.1%}, so it replaced the first model. Every class improved; "
                      "dents, tears and scratches remain the weak ones, as in the CarDD study [3]."]
    lines += ["", VISION_NOTES]
    return head + "\n".join(lines) + "\n"


VISION_NOTES = """**How the pipeline uses it.** The pipeline threshold is a confidence of 0.20. A
raster photo with at least one detection becomes an `image_damage` evidence whose confidence
is the detector's; automatic approval needs 0.70 or more, so a weak detection still goes to
a human. A photo with no detection is recorded as `image_inconclusive` and sent to human
review. It is never reported as "no damage" and never raises a fraud signal, because the
detector misses damage on part of the really damaged photos.

**Caveats.** Every VehiDE photo shows damage, so false alarms on undamaged cars could not be
measured. The dataset has 18 exact duplicate pairs, 5 of them across train and validation;
we kept the official split. Dents, tears and scratches are detected much less reliably than
broken glass or missing parts."""


def find_browser() -> str | None:
    for c in [os.environ.get("REPORT_BROWSER"),
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              shutil.which("chromium"), shutil.which("google-chrome")]:
        if c and Path(c).exists():
            return c
    return None


def main() -> int:
    md = (HERE / "REPORT.md").read_text(encoding="utf-8")
    team = HERE / "team.local.md"
    if not team.exists():
        print("warning: docs/report/team.local.md missing, the team table will be empty")
    md = md.replace("{{TEAM_TABLE}}",
                    team.read_text(encoding="utf-8") if team.exists() else "*Team table missing.*")
    md = md.replace("{{VISION_RESULTS}}", vision_section())

    OUT_DIR.mkdir(exist_ok=True)
    tmp_md = OUT_DIR / "report.build.md"
    tmp_css = OUT_DIR / "report.css"
    html = OUT_DIR / "report.html"
    tmp_md.write_text(md, encoding="utf-8")
    tmp_css.write_text(CSS, encoding="utf-8")
    subprocess.run(["pandoc", str(tmp_md), "-s", "--embed-resources", "--css", str(tmp_css),
                    "--resource-path", str(HERE), "--metadata", "lang=en", "-o", str(html)],
                   check=True)
    browser = find_browser()
    if not browser:
        print(f"No Edge/Chrome found; open {html} and print it to PDF.")
        return 1
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", html.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in (tmp_md, tmp_css):
        f.unlink(missing_ok=True)
    print(f"wrote {PDF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
