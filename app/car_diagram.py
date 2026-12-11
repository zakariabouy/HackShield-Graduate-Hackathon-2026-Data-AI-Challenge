"""Damage map: a top view of the car whose zones light up from the evidence.

Display only. Every colour comes from evidence the pipeline already produced: the zones named in
the declaration, the recorded statement and the repair estimate, the zones of the photos and
whether damage was found on them, and the zone mismatches the consistency auditor reported.
Nothing here feeds back into the decision.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Callable

PARTS = ["front", "engine", "glass", "roof", "rear", "left", "right"]
LABEL = {"front": "Front", "engine": "Engine", "glass": "Glass", "roof": "Roof", "rear": "Rear",
         "left": "Left side", "right": "Right side"}
SOURCE = {"description": "Declaration", "audio_zone": "Recorded statement", "document_zone": "Repair estimate",
          "image_damage": "Photo", "image_inconclusive": "Photo", "image_unanalysed": "Photo"}
PHOTO_KINDS = ("image_damage", "image_inconclusive", "image_unanalysed")
MISMATCH_CODES = ("zone_mismatch", "document_scope_mismatch")
MAX_PHOTOS, THUMB = 6, 440


def parts_of(zones: list[str], known_sides: set[str] = frozenset()) -> set[str]:
    """Canonical zones -> parts of the drawing.

    A bare "side" takes the side another source of the same file names; with none, it lights both."""
    z = set(zones)
    out = {p for p in PARTS if p in z}
    if "side" in z and not z & {"left", "right"}:
        out |= set(known_sides) or {"left", "right"}
    return out


def _thumb(path: Path | None, attrs: dict) -> str | None:
    """A real photo as a data URI, cropped to the detected area. None for a synthetic drawing.

    The synthetic test images are all the same generic car outline, whatever zone they stand for:
    the zone is in the description stored in the file. Shown next to the map, the drawing would
    look like it contradicts it, so the description is quoted instead (see ``build``)."""
    if path is None or path.suffix.lower() == ".svg":
        return None
    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
        boxes = [d["bbox"] for d in attrs.get("detections", []) if "bbox" in d]
        if boxes:  # crop to the detections, with a margin
            x1, y1 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x2, y2 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            mx, my = 0.25 * (x2 - x1) + 20, 0.25 * (y2 - y1) + 20
            im = im.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)), min(im.width, int(x2 + mx)), min(im.height, int(y2 + my))))
        im.thumbnail((THUMB, THUMB))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def build(full: dict, find_file: Callable[[str], Path | None]) -> dict:
    """What each part of the car is known for, and from which evidence."""
    parts: dict[str, dict] = {p: {"label": LABEL[p], "sources": []} for p in PARTS}
    unplaced, by_id, photos = [], {}, 0
    known_sides = {z for ev in full["evidences"] if ev["attributes"].get("kind") in SOURCE
                   for z in ev["attributes"].get("zones", []) if z in ("left", "right")}
    for ev in full["evidences"]:
        a = ev["attributes"]
        kind = a.get("kind")
        if kind not in SOURCE:
            continue
        item = {"id": ev["evidence_id"], "source": SOURCE[kind], "text": ev["claim"], "confidence": ev["confidence"],
                "ref": ev["source_ref"], "kind": kind}
        if kind in PHOTO_KINDS:
            # None: the photo was not assessed (nothing detected, or no vision model), which is not "no damage"
            item["damage"] = bool(a.get("damage_detected")) if kind == "image_damage" else None
            item["found"] = ", ".join(f'{d["type"].replace("_", " ")} {d["conf"]:.2f}' for d in a.get("detections", [])
                                      if "type" in d and "conf" in d) or a.get("severity", "")
            if str(a.get("file", "")).lower().endswith(".svg"):
                item["synthetic"] = a.get("caption", "")
            elif photos < MAX_PHOTOS:
                item["image"] = _thumb(find_file(a.get("file", "")), a)
                photos += 1
        zones = a.get("zones", [])
        where = parts_of(zones, known_sides)
        if "side" in zones and not set(zones) & {"left", "right"} and known_sides:
            item["note"] = ("This source says \"side\" without left or right. It is shown on this side because "
                            "another source of the file names it.")
        by_id[ev["evidence_id"]] = where
        if kind == "description" and not where:
            continue
        for p in sorted(where):
            parts[p]["sources"].append(item)
        if not where:
            unplaced.append(item)

    mismatched: set[str] = set()
    notes = []
    declared = next((by_id[e["evidence_id"]] for e in full["evidences"] if e["attributes"].get("kind") == "description"), set())
    for issue in full["consistency"]["issues"]:
        if not issue["code"].startswith(MISMATCH_CODES):
            continue
        groups = [by_id[i] for i in issue.get("evidence_ids", []) if by_id.get(i)]
        if declared and declared not in groups:
            groups.append(declared)
        if len(groups) > 1:
            mismatched |= set.union(*groups) - set.intersection(*groups)
            notes.append(issue["description"])

    for p, info in parts.items():
        kinds = {s["kind"] for s in info["sources"]}
        photo = [s for s in info["sources"] if s["kind"] == "image_damage"]  # only a photo with a verdict colours a zone
        if p in mismatched:
            info["status"] = "mismatch"
        elif any(s["damage"] for s in photo):
            info["status"] = "damage"
        elif photo:
            info["status"] = "clear"
        elif kinds:
            info["status"] = "mentioned"
        else:
            info["status"] = "none"
    # What opens first: a zone a photo or the auditor speaks about, then photos that carry no zone,
    # and only then a zone that is merely named in a text.
    first = next((p for p in PARTS if parts[p]["status"] in ("mismatch", "damage")), None)
    if first is None and any(u["kind"] in PHOTO_KINDS for u in unplaced):
        first = "unplaced"
    if first is None:
        first = next((p for p in PARTS if parts[p]["status"] != "none"), "unplaced" if unplaced else None)
    # A zone named in the recorded statement opens first: it is what the claimant just said.
    spoken = set().union(*[by_id[e["evidence_id"]] for e in full["evidences"]
                           if e["attributes"].get("kind") == "audio_zone" and e["evidence_id"] in by_id] or [set()])
    said = next((p for p in PARTS if p in spoken and parts[p]["status"] != "none"), None)
    if said:
        first = said
    unplaced_damage = sum(1 for u in unplaced if u.get("damage"))
    return {"parts": parts, "unplaced": unplaced, "notes": notes, "first": first, "unplaced_damage": unplaced_damage}


def has_content(diagram: dict) -> bool:
    return bool(diagram["first"])


HEIGHT = 400


def render(diagram: dict) -> str:
    """A self-contained HTML page (no network access) for ``st.iframe``."""
    return _PAGE.replace("__DATA__", json.dumps(diagram, ensure_ascii=False).replace("</", "<\\/"))


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box} html,body{margin:0;padding:0;background:#fff;color:#14193A;
  font-family:"Source Sans Pro","Source Sans 3","Segoe UI",Helvetica,Arial,sans-serif;font-size:14px}
#wrap{display:flex;gap:22px;align-items:stretch;height:392px}
#left{flex:0 0 54%;display:flex;flex-direction:column}
#car{flex:1;min-height:0;border:1px solid #D9DEED;border-radius:12px;background:#F8F9FD;padding:6px}
svg{width:100%;height:100%}
.z{cursor:pointer;stroke:#AEB6D3;stroke-width:1.5;fill:#fff;transition:fill .15s,stroke .15s}
.z:hover{stroke:#00008F;stroke-width:2.5}
.z.damage{fill:#F8C9C5;stroke:#B3261E} .z.mismatch{fill:#FFE2B8;stroke:#B25E00} .z.mentioned{fill:#D9DFF8;stroke:#1F3FD0}
.z.clear{fill:#DDF2E6;stroke:#1A7F4B} .z.sel{stroke:#00008F;stroke-width:4}
.lab{font-size:13px;font-weight:600;fill:#14193A;pointer-events:none;text-anchor:middle}
.dir{font-size:11px;fill:#5B6380;letter-spacing:.08em;text-anchor:middle}
#legend{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:8px;font-size:12.5px;color:#5B6380}
#legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px;border:1.5px solid}
#unplaced{margin-top:6px;font-size:12.5px}
#unplaced button{font:inherit;border:1px solid #D9DEED;background:#fff;border-radius:999px;padding:2px 10px;margin:2px 6px 0 0;cursor:pointer;color:#14193A}
#unplaced button:hover,#unplaced button.sel{border-color:#00008F;color:#00008F}
#unplaced button.dmg{background:#FDECEB;border-color:#B3261E;color:#8F1D17;font-weight:600;padding:4px 12px}
#detail{flex:1;min-width:0;border:1px solid #BFC7EE;background:#F6F7FD;border-radius:12px;padding:12px 14px;overflow:auto}
#detail h3{margin:0 0 2px 0;font-size:17px} #detail .st{font-size:12.5px;font-weight:600;border-radius:999px;padding:2px 10px;border:1px solid;display:inline-block;margin-bottom:8px}
.src{background:#fff;border:1px solid #D9DEED;border-radius:10px;padding:8px 10px;margin-top:8px}
.src b{font-size:13.5px} .src .conf{float:right;color:#5B6380;font-size:12px}
.src p{margin:3px 0 0 0;line-height:1.4} .src small{color:#5B6380;overflow-wrap:anywhere}
.src code{font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#00008F}
.src img{display:block;max-width:100%;max-height:150px;border-radius:8px;border:1px solid #D9DEED;margin-top:6px}
.note{margin-top:8px;color:#8A4A00;font-size:13px}
.syn{margin-top:6px;background:#F3F5FB;border-radius:8px;padding:6px 10px;font-size:12.5px;color:#2A3050;line-height:1.4}
.syn b{font-size:12.5px} .hint{color:#5B6380}
</style></head><body><div id="wrap"><div id="left"><div id="car">
<svg viewBox="0 0 560 290" preserveAspectRatio="xMidYMid meet">
  <text class="dir" x="24" y="149" transform="rotate(-90 24 149)">FRONT</text>
  <text class="dir" x="540" y="149" transform="rotate(90 540 149)">REAR</text>
  <rect x="118" y="36" width="64" height="16" rx="6" fill="#2A3050"/><rect x="378" y="36" width="64" height="16" rx="6" fill="#2A3050"/>
  <rect x="118" y="238" width="64" height="16" rx="6" fill="#2A3050"/><rect x="378" y="238" width="64" height="16" rx="6" fill="#2A3050"/>
  <path class="z" data-p="front" d="M130 50 H92 Q42 50 42 100 V190 Q42 240 92 240 H130 Z"/>
  <path class="z" data-p="rear" d="M430 50 H476 Q518 50 518 92 V198 Q518 240 476 240 H430 Z"/>
  <rect class="z" data-p="right" x="130" y="50" width="300" height="34"/>
  <rect class="z" data-p="left" x="130" y="206" width="300" height="34"/>
  <rect class="z" data-p="engine" x="130" y="84" width="88" height="122"/>
  <path class="z" data-p="glass" d="M218 84 H260 V206 H218 Z M392 84 H430 V206 H392 Z"/>
  <rect class="z" data-p="roof" x="260" y="84" width="132" height="122"/>
  <text class="lab" x="86" y="150">Front</text><text class="lab" x="174" y="150">Engine</text>
  <text class="lab" x="243" y="150" transform="rotate(-90 243 150)" style="font-size:11.5px">Glass</text>
  <text class="lab" x="415" y="150" transform="rotate(-90 415 150)" style="font-size:11.5px">Glass</text>
  <text class="lab" x="326" y="150">Roof</text><text class="lab" x="474" y="150">Rear</text>
  <text class="lab" x="280" y="72">Right side</text><text class="lab" x="280" y="228">Left side</text>
</svg></div>
<div id="legend"><span><i style="background:#F8C9C5;border-color:#B3261E"></i>Damage seen on a photo</span>
<span><i style="background:#D9DFF8;border-color:#1F3FD0"></i>Named in a text, no photo of this zone</span>
<span><i style="background:#DDF2E6;border-color:#1A7F4B"></i>Photo shows no damage</span>
<span><i style="background:#FFE2B8;border-color:#B25E00"></i>Sources disagree</span></div>
<div id="unplaced"></div></div><div id="detail"></div></div>
<script>
const D = __DATA__;
const STATUS = {damage: ["Damage seen on a photo", "#8F1D17", "#FDECEB", "#F1B5B0"], mentioned: ["Named in a text of the file, no photo of this zone", "#00008F", "#E8EBFA", "#BFC7EE"],
  clear: ["Photo shows no damage", "#14633B", "#E7F6EE", "#A9DCC0"], mismatch: ["Sources disagree", "#8A4A00", "#FFF3E0", "#F3CF9B"],
  none: ["Nothing in the file about this zone", "#555B70", "#EEF0F5", "#D9DEED"]};
const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const detail = document.getElementById("detail");
document.querySelectorAll(".z").forEach(el => { el.classList.add(D.parts[el.dataset.p].status); el.onclick = () => show(el.dataset.p); });
function card(s) {
  return '<div class="src"><span class="conf">confidence ' + Number(s.confidence).toFixed(2) + "</span><b>" + esc(s.source) + "</b>" +
    "<p dir='auto'>" + esc(s.text) + "</p>" + (s.found ? "<small>Found: " + esc(s.found) + "</small><br>" : "") +
    "<small><code>" + esc(s.id) + "</code> · " + esc(s.ref) + "</small>" + (s.note ? "<div class='note'>" + esc(s.note) + "</div>" : "") +
    (s.synthetic != null ? "<div class='syn'><b>Synthetic test image.</b> It is a generic drawing, the same outline for every zone. The zone is read from the description stored in the image" + (s.synthetic ? ": “" + esc(s.synthetic) + "”" : ".") + "</div>" : "") + (s.image ? '<img src="' + s.image + '" alt="photo">' : "") + "</div>";
}
function show(p) {
  document.querySelectorAll(".z").forEach(el => el.classList.toggle("sel", el.dataset.p === p));
  document.querySelectorAll("#unplaced button").forEach(b => b.classList.toggle("sel", p === "unplaced"));
  if (p === "unplaced") { detail.innerHTML = "<h3>Not placed on the car</h3><span class='hint'>Evidence that names no zone. On a real photo the detector finds the damage and its type, but it cannot tell which part of the car the photo shows, so no zone is coloured for it.</span>" + D.unplaced.map(card).join(""); return; }
  const info = D.parts[p], st = STATUS[info.status];
  detail.innerHTML = "<h3>" + esc(info.label) + "</h3><span class='st' style='color:" + st[1] + ";background:" + st[2] + ";border-color:" + st[3] + "'>" + st[0] + "</span>" +
    (info.sources.length ? info.sources.map(card).join("") : "<div class='hint'>No declaration, document or photo mentions this zone.</div>") +
    (info.status === "mismatch" ? D.notes.map(n => "<div class='note'>" + esc(n) + "</div>").join("") : "") +
    (info.status === "mentioned" && D.unplaced_damage ? "<div class='note'>This zone comes from the texts of the file only. The photo shows damage, but the detector cannot tell which part of the car it is, so it is listed under “Photo without a zone” and colours nothing here.</div>" : "");
}
if (D.unplaced.length) { const u = document.getElementById("unplaced"); const b = document.createElement("button");
  b.textContent = D.unplaced.map(s => s.source).filter((v, i, a) => a.indexOf(v) === i).join(", ") + " without a zone (" + D.unplaced.length + ")" + (D.unplaced_damage ? " · damage detected" : "");
  if (D.unplaced_damage) b.className = "dmg"; b.onclick = () => show("unplaced"); u.appendChild(b); }
if (D.first) show(D.first);
else detail.innerHTML = "<span class='hint'>Click a zone of the car to see what the file says about it.</span>";
</script></body></html>"""
