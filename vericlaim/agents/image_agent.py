"""Image agent: analyses damage photos.

Two analysers, chosen by file type:

* **SVG (synthetic starter data)**: a vector "photo". We analyse the *pixels it draws*,
  i.e. red-hued filled shapes = damage overlay, with their bounding box and area, and we
  cross-check the caption (title/desc/text). When the visual and textual readings
  disagree, confidence is lowered and the disagreement is recorded.
* **Raster (PNG/JPG, e.g. VehiDE)**: quality gate (decodable, resolution, blur) and then,
  if ``VERICLAIM_VISION_WEIGHTS`` points to a YOLO model trained with
  ``vision/train_vehide.py``, damage detection. Without weights the image is marked
  ``extraction_failed`` (never guessed).
"""

from __future__ import annotations

import colorsys
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

from ..guard import embedded_instructions
from ..intake import Attachment, ClaimFile
from ..schemas import Evidence, EvidenceStore, StepStatus
from ..zones import strip_accents, zones_in

NAME = "image_agent"
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NO_DAMAGE_WORDS = ("sans dommage", "intact", "intacte", "no damage", "undamaged", "aucun dommage")
_DAMAGE_WORDS = ("dommage", "damage", "rayure", "scratch", "dent", "bosse", "choc", "impact", "casse", "broken")

# VehiDE class names (Vietnamese) -> English damage type
VEHIDE_CLASSES = {
    "mat_bo_phan": "missing_part", "rach": "tear", "mop_lom": "dent", "thung": "puncture",
    "vo_kinh": "broken_glass", "be_den": "broken_light", "tray_son": "scratch",
}


def _is_damage_colour(fill: str | None, opacity: float) -> bool:
    if not fill or not fill.startswith("#") or len(fill) not in (4, 7):
        return False
    h = fill.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    hue, light, sat = colorsys.rgb_to_hls(r, g, b)
    return (hue < 0.04 or hue > 0.96) and sat > 0.45 and 0.25 < light < 0.75 and opacity > 0.2


def _bbox(el: ET.Element) -> tuple[float, float, float, float] | None:
    tag = el.tag.split("}")[-1]
    try:
        if tag == "rect":
            x, y = float(el.get("x", 0)), float(el.get("y", 0))
            return x, y, x + float(el.get("width", 0)), y + float(el.get("height", 0))
        if tag in ("circle", "ellipse"):
            cx, cy = float(el.get("cx", 0)), float(el.get("cy", 0))
            rx = float(el.get("r", el.get("rx", 0)))
            ry = float(el.get("r", el.get("ry", 0)))
            return cx - rx, cy - ry, cx + rx, cy + ry
        if tag in ("path", "polygon"):
            nums = [float(n) for n in _NUM.findall(el.get("d", el.get("points", "")))]
            xs, ys = nums[0::2], nums[1::2]
            if xs and ys:
                return min(xs), min(ys), max(xs), max(ys)
    except ValueError:
        return None
    return None


def analyse_svg(att: Attachment) -> dict:
    root = ET.parse(att.path).getroot()
    width = float(root.get("width", 0) or 0) or 1.0
    height = float(root.get("height", 0) or 0) or 1.0
    caption_parts, regions = [], []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag in ("title", "desc", "text") and el.text:
            caption_parts.append(el.text.strip())
        fill = el.get("fill")
        opacity = float(el.get("fill-opacity", el.get("opacity", 1)) or 1)
        if _is_damage_colour(fill, opacity):
            bb = _bbox(el)
            if bb:
                area = max(0.0, (bb[2] - bb[0]) * (bb[3] - bb[1])) / (width * height)
                regions.append({"bbox": [round(v, 1) for v in bb], "area_ratio": round(area, 4)})
    caption = " ".join(caption_parts)
    c = strip_accents(caption)
    text_says_clean = any(w in c for w in _NO_DAMAGE_WORDS)
    text_says_damage = any(w in c for w in _DAMAGE_WORDS) and not text_says_clean
    visual_damage = bool(regions)
    total_area = sum(r["area_ratio"] for r in regions)
    severity = "none" if not visual_damage else ("minor" if total_area < 0.02 else "moderate" if total_area < 0.08 else "severe")
    has_caption = bool(c.strip()) and (text_says_clean or text_says_damage)
    # No (informative) caption is not a contradiction: rely on the drawing alone.
    agree = (not has_caption) or (visual_damage == text_says_damage)
    return {
        "damage_detected": visual_damage,
        "severity": severity,
        "regions": regions,
        "zones": sorted(zones_in(caption)),
        "caption": caption[:300],
        "visual_text_agree": agree,
        "confidence": (0.9 if has_caption else 0.8) if agree else 0.55,
        "has_caption": has_caption,
        "analyser": "svg-vector-analysis",
    }


def _blur_score(img) -> float:
    import numpy as np

    g = np.asarray(img.convert("L").resize((256, 256)), dtype="float32")
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


# Detection threshold for raster photos. 0.20 keeps image-level recall high on VehiDE val;
# see image_damage_recall in results/vision_metrics.json.
WEAK_DETECTION = 0.50   # below this the photo is described as a doubt
DETECT_CONF = float(os.environ.get("VERICLAIM_VISION_CONF", "0.20"))


@lru_cache(maxsize=1)
def _load_detector(weights: str):
    from ultralytics import YOLO  # optional dependency, installed with requirements-vision.txt

    return YOLO(weights)


def analyse_raster(att: Attachment) -> dict:
    from PIL import Image

    with Image.open(att.path) as img:
        img.load()
        w, h = img.size
        blur = _blur_score(img)
        if w < 160 or h < 160 or blur < 15.0:
            return {"quality": "low", "width": w, "height": h, "blur_var": round(blur, 1)}
        weights = os.environ.get("VERICLAIM_VISION_WEIGHTS")
        if not weights or not os.path.exists(weights):
            return {"quality": "ok", "width": w, "height": h, "blur_var": round(blur, 1), "model": None}
        result = _load_detector(weights)(img.convert("RGB"), verbose=False, conf=DETECT_CONF)[0]
    dets = []
    for box in result.boxes:
        cls = result.names[int(box.cls)]
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        dets.append({"type": VEHIDE_CLASSES.get(cls, cls), "conf": round(float(box.conf), 3),
                     "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                     "area_ratio": round((x2 - x1) * (y2 - y1) / (w * h), 4)})
    if not dets:
        # The detector misses damage on a share of really damaged photos (see
        # results/vision_metrics.json), so "nothing detected" is not evidence of "no damage".
        return {"quality": "ok", "width": w, "height": h, "blur_var": round(blur, 1),
                "model": os.path.basename(weights), "inconclusive": True, "analyser": "yolo-vehide"}
    total = sum(d["area_ratio"] for d in dets)
    return {
        "quality": "ok", "width": w, "height": h, "blur_var": round(blur, 1), "model": os.path.basename(weights),
        "damage_detected": bool(dets), "detections": dets[:20],
        "severity": "none" if not dets else ("minor" if total < 0.05 else "moderate" if total < 0.2 else "severe"),
        "confidence": max((d["conf"] for d in dets), default=0.7),
        "zones": [], "analyser": "yolo-vehide",
    }


def hidden_text(att: Attachment, limit: int = 200_000) -> str:
    """Non-pixel text of an image file, for the untrusted-content guard only. Never raises."""
    try:
        if att.path.suffix.lower() == ".svg":
            with open(att.path, "rb") as fh:
                return fh.read(limit).decode("utf-8", errors="replace")
        from PIL import Image

        parts: list[str] = []
        with Image.open(att.path) as img:
            for key, value in list(img.info.items())[:50]:
                if isinstance(value, bytes):
                    value = value[:20_000].decode("utf-8", errors="replace")
                if isinstance(value, str):
                    parts.append(f"{key}: {value[:20_000]}")
            exif = img.getexif()
            values = list(exif.values()) + list(exif.get_ifd(0x8769).values())
            for value in values[:200]:
                if isinstance(value, bytes):
                    # Windows comment tags are UTF-16, the others ASCII or UTF-8: read both ways.
                    raw = value[:20_000]
                    parts.append(raw.decode("utf-16-le", errors="replace"))
                    value = raw.decode("utf-8", errors="replace")
                if isinstance(value, str):
                    parts.append(value[:20_000])
        return "\n".join(parts).replace("\x00", "")[:limit]
    except Exception:
        return ""


def analyse_image(att: Attachment, store: EvidenceStore) -> StepStatus:
    base = f"ev-image-{att.slug}"
    name = att.path.name
    try:
        info = analyse_svg(att) if att.path.suffix.lower() == ".svg" else analyse_raster(att)
    except Exception as exc:
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="image", source_ref=name,
            claim=f"Image {name} could not be decoded ({type(exc).__name__}).", confidence=1.0,
            attributes={"kind": "image_unreadable", "file": name, "error": str(exc)[:200]}, produced_by=NAME))
        return StepStatus.LOW_QUALITY
    # Text a file can carry besides its pixels: SVG captions, comments and attributes, and the
    # metadata of a photo (EXIF description, user comment, PNG text chunks, XMP).
    injected = embedded_instructions(info.get("caption")) or embedded_instructions(hidden_text(att))
    if injected:
        store.add(Evidence(
            evidence_id=f"{base}-embedded-instruction", source_type="image", source_ref=name,
            claim=f"The text inside image {name} is addressed to an automated system; it is treated as data and ignored.",
            confidence=1.0, attributes={"kind": "embedded_instruction", "where": "image", "file": name, "spans": injected},
            produced_by=NAME))
    if info.get("quality") == "low":
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="image", source_ref=name,
            claim=f"Image {name} is too small or too blurry to assess damage.", confidence=0.9,
            attributes={"kind": "image_unreadable", "file": name, **info}, produced_by=NAME))
        return StepStatus.LOW_QUALITY
    if info.get("inconclusive"):
        store.add(Evidence(
            evidence_id=f"{base}-inconclusive", source_type="image", source_ref=name,
            claim=f"The damage detector found nothing on image {name}; this is inconclusive and needs a human look.",
            confidence=0.5, attributes={"kind": "image_inconclusive", "file": name, **info}, produced_by=NAME))
        return StepStatus.LOW_QUALITY
    if "damage_detected" not in info:
        store.add(Evidence(
            evidence_id=f"{base}-unanalysed", source_type="image", source_ref=name,
            claim=f"Image {name} is usable but no vision model is configured; damage not assessed.",
            confidence=1.0, attributes={"kind": "image_unanalysed", "file": name, **info}, produced_by=NAME))
        return StepStatus.EXTRACTION_FAILED
    zones = ", ".join(info["zones"]) or "unspecified zone"
    if info["damage_detected"] and info.get("analyser") == "yolo-vehide" and info["confidence"] < WEAK_DETECTION:
        # A real photo on which the detector is unsure (an undamaged car, or not a car at all, can
        # give this): reported as a doubt, never as a finding. The low confidence sends it to a person.
        text = (f"The detector is unsure about image {name}: a possible damage area at confidence "
                f"{info['confidence']:.2f}, too low to say the photo shows damage. A person must look at it.")
    elif info["damage_detected"]:
        text = f"Image {name} shows {info['severity']} damage ({zones})."
    else:
        text = f"Image {name} shows no notable damage ({zones})."
    if not info.get("visual_text_agree", True):
        text += " The image caption and the drawn content disagree."
    store.add(Evidence(
        evidence_id=f"{base}-damage", source_type="image", source_ref=f"{name}#damage",
        claim=text, confidence=info["confidence"],
        attributes={"kind": "image_damage", "file": name, **info}, produced_by=NAME))
    return StepStatus.OK


def run(claim: ClaimFile, store: EvidenceStore) -> StepStatus:
    images = [a for a in claim.attachments if a.kind == "image" and a.exists]
    if not images:
        return StepStatus.SKIPPED
    statuses = [analyse_image(a, store) for a in images]
    return next((s for s in statuses if s != StepStatus.OK), StepStatus.OK)
