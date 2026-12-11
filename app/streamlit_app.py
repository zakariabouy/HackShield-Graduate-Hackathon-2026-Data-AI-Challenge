"""VeriClaim demo UI.  Run:  streamlit run app/streamlit_app.py

Three views:
* Claim: run any claim (official, sample, perturbed, generated, real photo, upload), try a
  "what if" change, and follow every citation of the decision back to its source.
* Review queue: what a claims handler would see for a batch of claims.
* Results: the measured figures of the repository.
* Audio lab: run the audio agent on one recording (or the microphone) and watch each model work.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import html
import io
import re
import json
import os
import shutil
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vericlaim.analysis import FRAUD_HIGH, FRAUD_MEDIUM  # noqa: E402
from vericlaim.intake import load_policies  # noqa: E402
from vericlaim import llm  # noqa: E402
from vericlaim.__main__ import _load_dotenv  # noqa: E402
from vericlaim.orchestrator import process_claim  # noqa: E402

_load_dotenv()  # local .env; on a host the same names come from its secrets as environment variables
LLM_FALLBACK = {"untrusted_input": "the file contains text addressed to an automated system",
                "unfaithful": "its text did not match the evidence", "citation_invalid": "its citations were not valid",
                "llm_error": "the service did not answer", "llm_disabled": "no endpoint is configured"}
from app import audio_replay, car_diagram, evidence_graph, live_statement, theme  # noqa: E402
from app.audio_lab import audio_lab_view  # noqa: E402

AUDIO_REPLAY = audio_replay.install()
live_statement.install_transcript_cache()   # a claim rerun does not transcribe again

st.set_page_config(page_title="VeriClaim · Outliers", page_icon="🛡️", layout="wide")
theme.install()

SYN = ROOT / "data/synthetic-dataset"
SAMPLE = ROOT / "data/sample-claim"
AUDIO = ROOT / "data/audio-claims"
GEN = ROOT / "data/generated"
VEHIDE_VAL = ROOT / "data/vehide/yolo/images/val"
DEFAULT_WEIGHTS = ROOT / "runs/vehide/weights/best.pt"
IMAGE_EXT = (".svg", ".png", ".jpg", ".jpeg", ".webp", ".bmp")

if not os.environ.get("VERICLAIM_VISION_WEIGHTS") and DEFAULT_WEIGHTS.exists():
    os.environ["VERICLAIM_VISION_WEIGHTS"] = str(DEFAULT_WEIGHTS)   # local model, when it has been trained

ROUTE = {"automatic": "Automatic decision", "human_review": "Human review", "fraud_review": "Fraud review"}
DECISION = {"covered": "Covered", "not_covered": "Not covered", "undetermined": "No automatic decision"}
STEP_LABEL = {
    "intake_validation": "Intake", "form_agent": "Form", "policy_agent": "Policy", "document_agent": "Documents",
    "image_agent": "Photos", "audio_agent": "Statement", "contract_rag": "Clauses", "consistency_audit": "Consistency", "fraud_scoring": "Fraud score",
    "arbiter": "Blind arbiter", "citation_validation": "Citation check", "llm_explanation": "LLM wording",
}
SOURCE_ICON = {"form": "📝", "contract": "📄", "pdf": "🧾", "image": "📷", "audio": "🎙️"}
# One-click demo path: (button, help, claim set, text that identifies the case in that set)
DEMO_CASES = [
    ("🎙️ Darija statement", "A statement recorded in Moroccan Darija: its date, damage zone and amount are read and checked against the form",
     "Recorded statements (audio)", "AUD-011"),
    ("🎤 Live statement", "The written declaration alone: record a statement with the microphone in the sidebar and "
     "watch the decision follow what was said", "Darija statements (real voices)", "CLM-DAR-001"),
    ("✅ Clean claim", "Official case 1: covered, paid automatically, every reason cited", "Official cases", "CLM-SYN-001"),
    ("🚩 Fraud case", "Official case 3: four fraud signals, sent to fraud review", "Official cases", "CLM-SYN-003"),
    ("🧩 Broken file", "The repair estimate is a corrupt PDF: no crash, the claim falls back to human review",
     "Perturbed official cases (330)", "001 · unreadable file · estimate replaced by a corrupt PDF"),
]
STATUS_TONE = {"ok": "ok", "skipped": "skip", "needs_human_review": "warn", "low_quality": "warn"}



# ------------------------------------------------------------------------------ claim sources
def att_path(a) -> str:
    return str(a["path"] if isinstance(a, dict) else a)


@st.cache_resource
def perturbed_cases():
    """The perturbation matrix of eval/perturb.py, with its fixture files in a temp folder."""
    from eval import perturb

    tmp = Path(tempfile.mkdtemp(prefix="vericlaim-pert-"))
    perturb._fixtures(tmp)
    out = {}
    for group, name, what, base_id, claim, policies, _exp in perturb.build_cases():
        out[f"{base_id[-3:]} · {group} · {what}"] = (claim, tmp, policies)
    return out


@st.cache_resource
def real_photo_cases():
    """CLM-SYN-001 with its drawing replaced by a real photo (local VehiDE validation images)."""
    if not (VEHIDE_VAL.is_dir() and os.environ.get("VERICLAIM_VISION_WEIGHTS")):
        return {}
    tmp = Path(tempfile.mkdtemp(prefix="vericlaim-photo-"))
    shutil.copy(SAMPLE / "repair-estimate.txt", tmp / "repair-estimate.txt")
    base = json.loads((SYN / "claims.json").read_text(encoding="utf-8"))[0]
    policies = load_policies(SYN / "policies.json")
    out = {}
    for i, photo in enumerate(sorted(VEHIDE_VAL.glob("*.jpg"))[:400:40], 1):
        shutil.copy(photo, tmp / f"photo-{i:02d}.jpg")
        c = copy.deepcopy(base)
        c["claim_id"] = f"CLM-PHOTO-{i:02d}"
        c["attachments"] = [f"photo-{i:02d}.jpg", "repair-estimate.txt"]
        out[f"CLM-PHOTO-{i:02d} · real photo with the official estimate"] = (c, tmp, policies)
    return out


@st.cache_data
def generated_cases(split: str):
    folder = GEN / split
    if not (folder / "claims.json").exists():
        return {}
    fam = {e["claim_id"]: e["family"] for e in json.loads((folder / "expected-results.json").read_text(encoding="utf-8"))}
    policies = load_policies(folder / "policies.json")
    return {f"{c['claim_id']} · {fam.get(c['claim_id'], '').replace('_', ' ')}": (c, folder, policies)
            for c in json.loads((folder / "claims.json").read_text(encoding="utf-8")) if isinstance(c, dict)}


def official_cases():
    policies = load_policies(SYN / "policies.json")
    out = {f"{c['claim_id']} · {c['incident']['description'][:60]}": (c, SYN, policies)
           for c in json.loads((SYN / "claims.json").read_text(encoding="utf-8"))}
    out["CLM-DEMO-001 · sample claim (embedded policy, 3 photos)"] = (
        json.loads((SAMPLE / "claim.json").read_text(encoding="utf-8")), SAMPLE, {})
    return out


def audio_cases():
    policies = load_policies(SYN / "policies.json")
    family = {e["claim_id"]: e.get("family", "") for e in json.loads((AUDIO / "expected-results.json").read_text(encoding="utf-8"))}
    return {f"{c['claim_id']} · {family.get(c['claim_id'], '').replace('_', ' ') or c['incident']['description'][:60]}":
            (c, AUDIO, policies) for c in json.loads((AUDIO / "claims.json").read_text(encoding="utf-8"))}


REAL_VOICES = "Darija statements (real voices)"


def real_voice_cases():
    """The written declaration (to record on, live), then the team's real recordings of data/audio-real."""
    policies = load_policies(SYN / "policies.json")
    out = {"CLM-DAR-001 · written declaration only: add the statement live": (live_statement.declaration(), AUDIO, policies)}
    out.update(live_statement.real_cases(policies))
    return out


def case_sets() -> dict:
    sets = {"Official cases": official_cases, "Perturbed official cases (330)": perturbed_cases}
    if (AUDIO / "claims.json").exists():
        sets["Recorded statements (audio)"] = audio_cases
    if real_photo_cases():
        sets["Real photos (local vision model)"] = real_photo_cases
    if live_statement.can_transcribe() or live_statement.real_cases({}):   # after the photos: ?set=real stays the photos
        sets[REAL_VOICES] = real_voice_cases
    for split, label in (("holdout", "Hold-out split (330)"), ("logic", "Exclusions and prompt injection (94)"),
                         ("test", "Validation split (93)"), ("dev", "Dev split (28)")):
        if (GEN / split / "claims.json").exists():
            sets[label] = lambda split=split: generated_cases(split)
    return sets


# ------------------------------------------------------------------------------ what-if
def apply_what_if(claim: dict, w: dict) -> dict:
    if not isinstance(claim, dict):
        return claim
    c = copy.deepcopy(claim)
    atts = c.get("attachments") if isinstance(c.get("attachments"), list) else []
    is_img = lambda a: att_path(a).lower().endswith(IMAGE_EXT)  # noqa: E731
    if w.get("no_estimate"):
        atts = [a for a in atts if is_img(a)]
    if w.get("no_photos"):
        atts = [a for a in atts if not is_img(a)]
    c["attachments"] = atts
    inc = c.get("incident") if isinstance(c.get("incident"), dict) else {}
    if w.get("shift"):
        try:
            inc["date"] = (date.fromisoformat(inc["date"]) + timedelta(days=w["shift"])).isoformat()
        except (KeyError, TypeError, ValueError):
            pass
    if w.get("factor", 1.0) != 1.0:
        holder = c if "estimated_amount_eur" in c else inc
        if isinstance(holder.get("estimated_amount_eur"), (int, float)):
            holder["estimated_amount_eur"] = round(holder["estimated_amount_eur"] * w["factor"])
    return c


NEW_CLAIM, UPLOAD_CLAIM = "➕ New claim (fill in a form)", "Upload a claim (claim.json)"
INCIDENT_TYPES = {"Collision": "collision", "Mechanical failure": "mechanical_failure", "Theft": "theft",
                  "Broken glass": "glass", "Vandalism": "vandalism", "Fire": "fire", "Natural event (flood, hail)": "natural_event",
                  "Not stated": None}


def upload_folder(keyed, files) -> Path:
    """A folder holding the uploaded files, named from their content so a rerun reuses it."""
    h = hashlib.sha1()
    for f in keyed:
        h.update(Path(f.name).name.encode("utf-8", "replace") + b"\0" + f.getvalue())
    folder = Path(tempfile.gettempdir()) / "vericlaim-upload" / h.hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        target = folder / Path(f.name.replace("\\", "/")).name
        if not target.exists():
            target.write_bytes(f.getvalue())
    return folder


def new_claim_form():
    """A claim typed in the sidebar: no JSON to write. Returns (claim, folder, policies)."""
    policies = load_policies(SYN / "policies.json")
    st.caption("Fill in the declaration, add the photos and the repair estimate, and the decision appears on the right. "
               "Leave something out to see how a missing piece is handled.")

    def label(pid):
        p = policies[pid]
        return (f"{pid} · {', '.join(c.replace('_', ' ') for c in p['coverage'])} · {p['effective_from']} to "
                f"{p['effective_to']} · deductible {p['deductible_eur']} EUR")
    pid = st.selectbox("Policy", [*policies, "(no policy)"], format_func=lambda x: label(x) if x in policies else x, key="nc_policy")
    cid = st.text_input("Claim number", "JURY-001", key="nc_id")
    has_date = st.checkbox("Incident date known", value=True, key="nc_has_date")
    when = st.date_input("Incident date", value=date(2026, 11, 17), key="nc_date", disabled=not has_date)
    kind = st.selectbox("Incident type", list(INCIDENT_TYPES), key="nc_type")
    text = st.text_area("What happened (French, English or Darija)", "Another car hit my left front door while I was parked.",
                        key="nc_desc", height=110)
    amount = st.number_input("Declared amount (EUR, 0 = not stated)", min_value=0, value=1850, step=50, key="nc_amount")
    files = st.file_uploader("Photos, repair estimate (PDF or text), recording", accept_multiple_files=True, key="nc_files")
    bare = st.checkbox("Send the claim with no attachment at all", value=False, key="nc_bare", disabled=bool(files))
    samples = not files and not bare
    if samples:
        st.caption("No file added yet, so the sample photo and estimate are used (left front door, 1,850 EUR, dated "
                   "2026-11-18). Your own files replace them.")
    folder = upload_folder(files or [], files or [])
    names = [Path(f.name.replace("\\", "/")).name for f in files or []]
    if samples:
        for name in ("damage-left-side.svg", "repair-estimate.txt"):
            if not (folder / name).exists():
                shutil.copy(SAMPLE / name, folder / name)
            names.append(name)
    claim = {"claim_id": cid.strip(), "incident": {"description": text.strip()}, "attachments": names,
             "reported_by": "policyholder"}
    if pid in policies:
        claim["policy_id"] = pid
    if has_date:
        claim["incident"]["date"] = when.isoformat()
    if INCIDENT_TYPES[kind]:
        claim["incident"]["type"] = INCIDENT_TYPES[kind]
    if amount:
        claim["estimated_amount_eur"] = amount
    return claim, folder, policies


def run(claim, base, policies, use_llm=False):
    try:
        return process_claim(claim, base, policies, use_llm=use_llm), None
    except Exception as exc:  # shown to the user, never hidden
        return None, f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------------------------ rendering helpers
def file_of(name: str, claim: dict, base: Path) -> Path | None:
    for a in claim.get("attachments", []) if isinstance(claim.get("attachments"), list) else []:
        if isinstance(a, (str, dict)) and Path(att_path(a)).name == name:
            p = (Path(base) / att_path(a)).resolve()
            return p if p.is_file() else None
    return None


def svg_with_boxes(path: Path, regions: list[dict]) -> str:
    svg = path.read_text(encoding="utf-8", errors="replace")
    boxes = "".join(
        f'<rect x="{r["bbox"][0] - 6}" y="{r["bbox"][1] - 6}" width="{r["bbox"][2] - r["bbox"][0] + 12}" '
        f'height="{r["bbox"][3] - r["bbox"][1] + 12}" fill="none" stroke="#0057ff" stroke-width="5" stroke-dasharray="14 8"/>'
        f'<text x="{r["bbox"][0] - 6}" y="{r["bbox"][1] - 14}" font-size="22" font-family="Arial" font-weight="bold" '
        f'fill="#0057ff">damage · {100 * r["area_ratio"]:.1f}% of image</text>' for r in regions)
    if "</svg>" in svg:
        svg = svg.replace("</svg>", boxes + "</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode()


def raster_with_boxes(path: Path, dets: list[dict]) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(path) as im:
        im = im.convert("RGB")
    scale = max(1.0, max(im.size) / 900)
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", int(20 * scale))
    except OSError:
        font = ImageFont.load_default()
    for d in dets:
        if "bbox" not in d:
            continue
        x1, y1, x2, y2 = d["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 87, 255), width=int(4 * scale))
        label = f"{d['type']} {d['conf']:.2f}"
        tw = draw.textlength(label, font=font)
        draw.rectangle([x1, max(0, y1 - 26 * scale), x1 + tw + 10, y1], fill=(0, 87, 255))
        draw.text((x1 + 5, max(0, y1 - 25 * scale)), label, fill="white", font=font)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def show_photo(path: Path, ev: dict | None, where=st):
    """Draw a photo with what the image agent found on it."""
    attrs = (ev or {}).get("attributes", {})
    try:
        if path.suffix.lower() == ".svg":
            src = svg_with_boxes(path, attrs.get("regions", []))
            where.markdown(f'<img src="{src}" style="width:100%;border-radius:8px;border:1px solid #ddd"/>', unsafe_allow_html=True)
        else:
            where.image(raster_with_boxes(path, attrs.get("detections", [])), width="stretch")
    except Exception as exc:
        where.error(f"{path.name} cannot be displayed ({type(exc).__name__}).")
    kind = attrs.get("kind")
    if kind == "image_damage":
        found = (", ".join(sorted({d["type"] for d in attrs.get("detections", [])})) or attrs.get("severity", ""))
        verdict = f"damage found ({found})" if attrs.get("damage_detected") else "no damage found"
        where.caption(f"{path.name} · {verdict} · confidence {ev['confidence']:.2f} · {attrs.get('analyser', '')}")
        if path.suffix.lower() == ".svg" and attrs.get("zones"):
            # every synthetic image is the same generic outline: say where its zone comes from
            where.caption(f"Synthetic test drawing, the same outline for every zone. Its zone ({', '.join(attrs['zones'])}) "
                          f"is read from the description stored in the image: “{attrs.get('caption', '')}”")
    elif ev:
        where.caption(f"{path.name} · {ev['claim']}")
    else:
        where.caption(path.name)


def document_text(path: Path) -> str:
    from vericlaim.agents.document_agent import read_text
    from vericlaim.intake import Attachment

    try:
        return read_text(Attachment(path=path, kind="document"))
    except Exception:
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return f"[unreadable: {type(exc).__name__}]"


def doc_html(text: str, spans: list[str]) -> str:
    out = html.escape(text[:4000])
    for s in spans:
        s = html.escape(s.strip())
        if s and s in out:
            out = out.replace(s, f"<mark>{s}</mark>", 1)
    return f'<div class="vc-doc">{out or "[empty file]"}</div>'


def resolve_pointer(obj, pointer: str):
    for part in [p for p in pointer.split("/") if p]:
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def show_source(cid: str, ctx: dict):
    """The inspector: where a cited evidence or clause comes from."""
    full, claim, base = ctx["full"], ctx["claim"], ctx["base"]
    if not cid.startswith("ev-"):
        cl = next((c for c in full["clauses"] if c["clause_id"] == cid), None)
        if not cl:
            st.error(f"{cid} is not among the retrieved clauses.")
            return
        st.markdown(f'<div class="vc-src">📄 <b>Contract clause {cl["clause_id"]} · {html.escape(cl["title"])}</b><br>'
                    f'<i>“{html.escape(cl["text"])}”</i><br><small>Source: data/contracts/auto-policy.md · retrieved with score '
                    f'{cl["score"]:.2f} for the query “{html.escape(cl.get("query", ""))}”</small></div>', unsafe_allow_html=True)
        return
    ev = next((e for e in full["evidences"] if e["evidence_id"] == cid), None)
    if not ev:
        st.error(f"{cid} does not exist in the EvidenceStore.")
        return
    attrs = ev["attributes"]
    st.markdown(f'<div class="vc-src">{SOURCE_ICON.get(ev["source_type"], "•")} <b><code>{cid}</code></b><br>'
                f'{html.escape(ev["claim"])}<br><small>Source: <b>{html.escape(ev["source_ref"])}</b> · produced by '
                f'{ev["produced_by"]} · confidence {ev["confidence"]:.2f}</small></div>', unsafe_allow_html=True)
    ref = ev["source_ref"]
    if ev["source_type"] == "form" and ref.startswith("claim.json#"):
        value = resolve_pointer(claim, ref.split("#", 1)[1])
        st.code(f"{ref.split('#', 1)[1]} = {json.dumps(value, ensure_ascii=False)}", language="json")
    elif ev["source_type"] == "contract":
        st.code(json.dumps({k: v for k, v in attrs.items() if k != "kind"}, ensure_ascii=False, indent=1), language="json")
    elif ev["source_type"] == "image":
        p = file_of(attrs.get("file", ""), claim, base)
        if p:
            show_photo(p, ev)
    elif ev["source_type"] == "pdf":
        p = file_of(attrs.get("file", ""), claim, base)
        if p:
            st.markdown(doc_html(document_text(p), [attrs.get("span", ""), attrs.get("text", "")]), unsafe_allow_html=True)
        elif attrs.get("file"):
            st.caption(f"{attrs['file']} is listed in the claim but the file is not there.")
    elif ev["source_type"] == "audio":
        p = file_of(attrs.get("file", ""), claim, base)
        m = re.search(r"#t=([\d.]+),([\d.]+)$", ref)
        if p:
            st.audio(str(p), start_time=int(float(m.group(1))) if m else 0,
                     end_time=int(float(m.group(2))) + 1 if m else None)
            if m:
                st.caption(f"Plays the cited part of the recording: {float(m.group(1)):.1f}–{float(m.group(2)):.1f} s.")
        if attrs.get("text"):
            st.markdown(f'<div dir="auto" class="vc-doc">{html.escape(attrs["text"])}</div>', unsafe_allow_html=True)
    with st.expander("Evidence record (JSON)"):
        st.json(ev)


def citations(ids: list[str], key: str, ctx: dict):
    ids = list(dict.fromkeys(ids))
    if not ids:
        return
    picked = st.pills("Cited evidence and clauses (click one to see its source)", ids, key=key, label_visibility="collapsed")
    if picked:
        show_source(picked, ctx)


def pipeline_strip(trace: list[dict]):
    chips = []
    for s in trace:
        note = "" if s["status"] == "ok" else f" · {s['status'].replace('_', ' ')}"
        chips.append(theme.chip(STEP_LABEL.get(s["step"], s["step"]) + note, STATUS_TONE.get(s["status"], "bad")))
    st.markdown('<div class="vc-strip">' + '<span class="vc-arrow">▸</span>'.join(chips) + "</div>", unsafe_allow_html=True)


def decision_tone(d: dict) -> str:
    """Colour of a decision: the route when a person must look, otherwise covered or not covered."""
    return theme.ROUTE_TONE[d["route"]] if d["route"] != "automatic" else theme.DECISION_TONE[d["decision"]]


def banner(d: dict):
    tone = decision_tone(d)
    kpis = ""
    if d["eligible_amount_eur"] is not None and d["decision"] == "covered":
        kpis += theme.kpi("Payable", f"{d['eligible_amount_eur']:,.0f} EUR")
    kpis += theme.kpi("Fraud score", f"{d['fraud_score']:.2f}", str(d["fraud_risk"]))
    st.markdown(
        f'<div class="vc-decision" style="border-left-color:{theme.EDGE[tone]}"><div>'
        f'<div class="vc-eyebrow">Decision</div><div class="vc-d-title">Claim {html.escape(str(d["claim_id"]))}</div>'
        + theme.badge(DECISION[d["decision"]], theme.DECISION_TONE[d["decision"]], large=True)
        + theme.badge(ROUTE[d["route"]], theme.ROUTE_TONE[d["route"]], large=True)
        + f'</div><div class="vc-kpis">{kpis}</div></div>', unsafe_allow_html=True)


def fraud_panel(full: dict, ctx: dict):
    fr = full["fraud"]
    st.markdown(f"**Fraud score {fr['score']:.2f}** · {fr['level']} · below {FRAUD_MEDIUM:.2f} automatic, "
                f"{FRAUD_MEDIUM:.2f} to {FRAUD_HIGH:.2f} human review, {FRAUD_HIGH:.2f} and above fraud review")
    st.markdown(f'<div class="vc-gauge"><div class="vc-needle" style="left:calc({min(fr["score"], 1) * 100:.1f}% - 2px)"></div></div>'
                f'<div class="vc-gauge-scale"><span style="width:{FRAUD_MEDIUM * 100:.0f}%">Automatic</span>'
                f'<span style="width:{(FRAUD_HIGH - FRAUD_MEDIUM) * 100:.0f}%">Human review</span><span>Fraud review</span></div>',
                unsafe_allow_html=True)
    if not fr["signals"]:
        st.success("No fraud signal on this claim.")
    else:
        product = " × ".join(f"(1 − {s['weight']:.2f})" for s in fr["signals"])
        st.caption(f"Signals are combined as independent clues: score = 1 − {product} = {fr['score']:.2f}. "
                   "A signal is a reason to look, never proof of fraud (clause C-04).")
        for i, s in enumerate(fr["signals"]):
            with st.container(border=True):
                a, b = st.columns([1, 3])
                a.markdown(f"**+{s['weight']:.2f}** `{s['code']}`")
                a.markdown(f'<div class="vc-bar" style="width:{max(4, s["weight"] * 200):.0f}%"></div>', unsafe_allow_html=True)
                with b:
                    st.write(s["description"])
                    citations(s["evidence_ids"], f"sig-{ctx['uid']}-{i}", ctx)
    cons = full["consistency"]
    st.markdown("**Cross-source consistency** " + theme.badge(cons["status"].replace("_", " "),
                                                               "ok" if not cons["issues"] else "warn"), unsafe_allow_html=True)
    for i in cons["issues"]:
        st.markdown(theme.card(theme.badge(i["severity"], "warn") + html.escape(i["description"])), unsafe_allow_html=True)
    if full["missing_evidence"]:
        st.warning("Missing evidence: " + ", ".join(m.replace("_", " ") for m in full["missing_evidence"])
                   + ". Missing evidence is not treated as fraud (clause C-03).")


# ------------------------------------------------------------------------------ claim view
def claim_view(claim, base, policies, use_llm, what_if, uid):
    baseline = None
    if what_if.get("no_estimate") or what_if.get("no_photos") or what_if.get("shift") or what_if.get("factor", 1.0) != 1.0:
        baseline, _ = run(claim, base, policies)
        claim = apply_what_if(claim, what_if)
    res, error = run(claim, base, policies, use_llm)
    if error:
        st.error(f"The pipeline crashed on this input: {error}")
        return
    d, full = res["decision"], res["evidence_store_full"]
    ctx = {"full": full, "claim": claim if isinstance(claim, dict) else {}, "base": base, "uid": uid}

    banner(d)
    if baseline:
        b = baseline["decision"]
        st.info(f"What-if active. Original file: **{DECISION[b['decision']]}**, {ROUTE[b['route']].lower()}, fraud score "
                f"{b['fraud_score']:.2f}. After the change: **{DECISION[d['decision']]}**, {ROUTE[d['route']].lower()}, "
                f"fraud score {d['fraud_score']:.2f}.")
    pipeline_strip(res["trace"])
    st.caption(f"{len(full['evidences'])} pieces of evidence · {len(full['clauses'])} clauses retrieved · "
               f"{res['latency_ms']:.0f} ms · EvidenceStore schema {'valid' if res['schema_valid'] else 'INVALID'} · "
               "the arbiter read the EvidenceStore only, never the files")
    if res["intake_issues"]:
        st.warning("Intake: " + "; ".join(f"{i['code'].replace('_', ' ')} ({i['severity']})" for i in res["intake_issues"]))

    st.subheader("From the decision to its proof")
    graph = evidence_graph.build(d, full, DECISION[d["decision"]], ROUTE[d["route"]], decision_tone(d))
    st.iframe(evidence_graph.render(graph), height=evidence_graph.height(graph))

    car = car_diagram.build(full, lambda name: file_of(name, ctx["claim"], base))
    if car_diagram.has_content(car):
        st.subheader("Where the damage is")
        st.iframe(car_diagram.render(car), height=car_diagram.HEIGHT)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Why this decision")
        if res["llm"].get("used"):
            st.write(d["explanation"])
            st.caption(f"Reworded by {os.environ.get('LLM_MODEL', 'a language model')}; citations and numbers "
                       "were checked against the evidence before display.")
        elif use_llm:
            st.caption("The language model was not used for this file ("
                       + LLM_FALLBACK.get(str(res["llm"].get("fallback")).split(":")[0], "its answer was not accepted")
                       + "). The standard wording is shown.")
        for n, r in enumerate(d["reasons"]):
            with st.container(border=True):
                st.markdown(f'<div class="vc-c-head" style="display:flex;gap:8px;align-items:center;font-weight:600">'
                            f'<span class="vc-num">{n + 1}</span>{html.escape(r["code"].replace("_", " ").capitalize())}</div>',
                            unsafe_allow_html=True)
                st.write(r["text"])
                citations(r["citations"], f"reason-{uid}-{n}", ctx)
        if d["route"] != "automatic":
            st.markdown("**Handler action** (the system stops here; a person decides)")
            a, b, c = st.columns(3)
            handled = st.session_state.setdefault("handled", {})
            if a.button("Approve payment", key=f"ok-{uid}", width="stretch"):
                handled[d["claim_id"]] = "approved by handler"
            if b.button("Ask for documents", key=f"docs-{uid}", width="stretch"):
                handled[d["claim_id"]] = "documents requested"
            if c.button("Escalate", key=f"esc-{uid}", width="stretch"):
                handled[d["claim_id"]] = "escalated"
            if d["claim_id"] in handled:
                st.success(f"Recorded for this session: {handled[d['claim_id']]}.")
    with right:
        st.subheader("The claim file")
        inc = ctx["claim"].get("incident") if isinstance(ctx["claim"].get("incident"), dict) else {}
        amount = ctx["claim"].get("estimated_amount_eur", inc.get("estimated_amount_eur"))
        st.markdown(theme.key_values([("Incident", inc.get("type", "incident")), ("Date", inc.get("date", "?")),
                                      ("Declared amount", f"{amount} EUR")])
                    + f'<div class="vc-quote">“{html.escape(str(inc.get("description", "")))}”</div>', unsafe_allow_html=True)
        atts = ctx["claim"].get("attachments") if isinstance(ctx["claim"].get("attachments"), list) else []
        by_file = {e["attributes"].get("file"): e for e in full["evidences"] if e["source_type"] == "image"}
        shown = False
        for a in atts:
            if not isinstance(a, (str, dict)):
                continue
            name = Path(att_path(a)).name
            p = file_of(name, ctx["claim"], base)
            if p is None:
                st.caption(f"📎 {name} · listed but missing")
            elif name.lower().endswith(IMAGE_EXT):
                show_photo(p, by_file.get(name))
            else:
                spans = [e["attributes"].get("span", "") for e in full["evidences"] if e["attributes"].get("file") == name]
                with st.expander(f"🧾 {name}", expanded=not shown):
                    st.markdown(doc_html(document_text(p), spans), unsafe_allow_html=True)
                shown = True
        if not atts:
            st.caption("No attachment in this file.")

    tabs = st.tabs(["Fraud score", "EvidenceStore", "Contract clauses", "Letter draft", "Trace", "JSON"])
    with tabs[0]:
        fraud_panel(full, ctx)
    with tabs[1]:
        cited = set(d["citations"])
        n_cited = sum(e["evidence_id"] in cited for e in full["evidences"])
        st.caption(f"{len(full['evidences'])} pieces of evidence, {n_cited} cited by the decision. "
                   "Switch on “Show source” under a card to see where it comes from.")
        cols = st.columns(2, gap="medium")
        for n, e in enumerate(full["evidences"]):
            with cols[n % 2]:
                st.markdown(theme.card(
                    f'{SOURCE_ICON.get(e["source_type"], "•")} <code>{html.escape(e["evidence_id"])}</code>'
                    + (theme.badge("Cited", "ok") if e["evidence_id"] in cited else ""),
                    html.escape(e["claim"]),
                    f'{html.escape(e["source_ref"])} · {html.escape(e["produced_by"].replace("_", " "))}'
                    f'<div class="vc-meter"><div style="width:{100 * e["confidence"]:.0f}%"></div></div>',
                    right=f'confidence {e["confidence"]:.2f}'), unsafe_allow_html=True)
                if st.toggle("Show source", key=f"evsrc-{uid}-{n}"):
                    show_source(e["evidence_id"], ctx)
    with tabs[2]:
        for c in full["clauses"]:
            is_cited = c["clause_id"] in d["citations"]
            st.markdown(theme.card(
                f'📄 <code>{html.escape(c["clause_id"])}</code>{html.escape(c["title"])}'
                + theme.badge("Cited" if is_cited else "Retrieved, not cited", "ok" if is_cited else "skip"),
                html.escape(c["text"]), right=f'retrieval score {c["score"]:.2f}'), unsafe_allow_html=True)
    with tabs[3]:
        st.caption("Draft only. A handler validates it before anything is sent.")
        st.text_area("Letter", res["letter"], height=260, label_visibility="collapsed", key=f"letter-{uid}")
        st.download_button("Download letter", res["letter"], f"{d['claim_id']}-letter.txt", key=f"dl-letter-{uid}")
    with tabs[4]:
        rows = []
        for n, s in enumerate(res["trace"], 1):
            note = " · ".join(f"{k.replace('_', ' ')}: {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}"
                              for k, v in s.items() if k not in ("step", "status", "latency_ms") and v not in ([], {}, None, ""))
            rows.append(f'<div class="vc-trace"><span class="vc-num">{n}</span><b>{html.escape(STEP_LABEL.get(s["step"], s["step"]))}</b>'
                        + theme.chip(s["status"].replace("_", " "), STATUS_TONE.get(s["status"], "bad"))
                        + f'<span class="vc-t-note">{html.escape(note)}</span>'
                        + (f'<span class="vc-t-ms">{s["latency_ms"]:.2f} ms</span>' if isinstance(s.get("latency_ms"), (int, float))
                           else "<span></span>") + "</div>")
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.caption(f"LLM: {res['llm'].get('fallback') or 'used'} · decision status: {d.get('status', 'ok')}")
    with tabs[5]:
        st.download_button("Download decision JSON", json.dumps(res, indent=2, ensure_ascii=False), f"{d['claim_id']}.json",
                           key=f"dl-json-{uid}")
        st.json(res, expanded=1)


# ------------------------------------------------------------------------------ review queue
@st.cache_data(show_spinner="Running the pipeline on the whole set...")
def run_batch(set_name: str):
    rows = []
    for label, (claim, base, policies) in case_sets()[set_name]().items():
        res, error = run(claim, base, policies)
        if error:
            rows.append({"case": label, "claim": "?", "route": "crash", "fraud score": 0.0, "decision": "crash",
                         "why": error, "missing": "", "failed steps": ""})
            continue
        d, full = res["decision"], res["evidence_store_full"]
        rows.append({
            "case": label, "claim": str(d["claim_id"]), "route": d["route"], "fraud score": round(d["fraud_score"], 2),
            "decision": d["decision"], "why": d["reasons"][0]["text"] if d["reasons"] else "",
            "missing": ", ".join(m.replace("_", " ") for m in full["missing_evidence"]),
            "failed steps": ", ".join(f"{STEP_LABEL.get(s['step'], s['step'])}: {s['status'].replace('_', ' ')}" for s in res["trace"]
                                      if s["status"] not in ("ok", "skipped", "needs_human_review")),
            "ms": round(res["latency_ms"], 1)})
    return rows


def queue_view(set_name: str):
    rows = run_batch(set_name)
    n = len(rows)
    count = lambda r: sum(x["route"] == r for x in rows)  # noqa: E731
    c = st.columns(5)
    c[0].metric("Claims received", n, border=True)
    c[1].metric("Decided automatically", count("automatic"), f"{100 * count('automatic') / max(1, n):.0f}%", delta_color="off", border=True)
    c[2].metric("Human review", count("human_review"), border=True)
    c[3].metric("Fraud review", count("fraud_review"), border=True)
    c[4].metric("Mean time per claim", f"{sum(x.get('ms', 0) for x in rows) / max(1, n):.0f} ms", border=True)
    st.caption("Only claims that need a person are listed. Fraud reviews come first, then by fraud score. "
               "Select a row and open the claim to see its evidence.")
    show = st.segmented_control("Queue", ["Needs a person", "Fraud review", "Human review", "Automatic", "All"],
                                default="Needs a person", label_visibility="collapsed")
    keep = {"Needs a person": ("fraud_review", "human_review", "crash"), "Fraud review": ("fraud_review",),
            "Human review": ("human_review",), "Automatic": ("automatic",), "All": None}[show or "Needs a person"]
    handled = st.session_state.get("handled", {})
    order = {"crash": 0, "fraud_review": 1, "human_review": 2, "automatic": 3}
    view = sorted([r for r in rows if keep is None or r["route"] in keep], key=lambda r: (order[r["route"]], -r["fraud score"]))
    table = [{"priority": {"fraud_review": "🔴 fraud review", "human_review": "🟠 human review", "automatic": "🟢 automatic",
                           "crash": "⚫ crash"}[r["route"]],
              "claim": r["claim"], "fraud score": r["fraud score"], "why it is here": r["why"], "missing evidence": r["missing"],
              "failed steps": r["failed steps"], "handler": handled.get(r["claim"], "")} for r in view]
    sel = st.dataframe(table, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", height=420,
                       column_config={"fraud score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
                       key=f"queue-{set_name}")
    if sel.selection.rows:
        r = view[sel.selection.rows[0]]
        if st.button(f"Open claim {r['claim']}", type="primary"):
            st.session_state["goto"] = (set_name, r["case"])
            st.rerun()


# ------------------------------------------------------------------------------ results view
def results_view():
    path = ROOT / "results/metrics.json"
    if not path.exists():
        st.info("Run `python -m eval.run_eval` to produce the results.")
        return
    m = json.loads(path.read_text(encoding="utf-8"))
    h, pm = m["splits"]["holdout"], m["perturbation_matrix"]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    ci = lambda x: f"95% CI {100 * x[0]:.1f} to {100 * x[1]:.1f}%"  # noqa: E731
    st.subheader("Measured on 330 held-out claims, generated after the rules were frozen")
    c = st.columns(4)
    c[0].metric("Decision and route correct", pct(h["decision_and_route_accuracy"]), ci(h["decision_and_route_ci95"]), delta_color="off", border=True)
    c[1].metric("Fraud-review recall", pct(h["fraud_review"]["recall"]), ci(h["fraud_review_recall_ci95"]), delta_color="off", border=True)
    c[2].metric("Decisions with an invalid citation", pct(h["invalid_citation_rate"]), border=True)
    c[3].metric("Perturbed official claims that hold", f"{pm['passed']} / {pm['n_cases']}", f"{pm['n_perturbation_types']} kinds of perturbation",
                delta_color="off", border=True)
    a, b = st.columns(2)
    chart = ROOT / "results/fraud_score_distribution.png"
    if chart.exists():
        a.image(str(chart), caption="Fraud score by expected route (hold-out and perturbations)")
    vis = ROOT / "results/vision_metrics.json"
    if vis.exists():
        v = json.loads(vis.read_text(encoding="utf-8"))
        b.markdown(f"**Vision model on VehiDE** ({v.get('model', 'yolo')}, {v.get('val_images', '?')} validation photos) · "
                   "mAP50 per damage class")
        b.markdown("".join(theme.hbar(k.replace("_", " "), x) for k, x in
                           sorted(v.get("per_class_mAP50", {}).items(), key=lambda kv: -kv[1])), unsafe_allow_html=True)
        b.caption(f"Overall mAP50 {v['mAP50']:.2f}. A photo with no detection is treated as inconclusive and sent to a person.")
    with st.expander("Full evaluation report (results/metrics.md)"):
        st.markdown((ROOT / "results/metrics.md").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------ page
sets = case_sets()
if "goto" in st.session_state:                       # set by the review queue before widgets are created
    st.session_state["view"] = "Claim"
    st.session_state["set"], st.session_state["case"] = st.session_state.pop("goto")

if "linked" not in st.session_state:                 # deep link: ?view=queue&set=hold-out&case=CLM-SYN-003
    st.session_state["linked"] = True
    q = st.query_params
    views = {"claim": "Claim", "queue": "Review queue", "results": "Results", "audio": "Audio lab"}
    if q.get("view", "").lower() in views:
        st.session_state["view"] = views[q["view"].lower()]
    chosen = next((name for name in sets if q.get("set", "~none~").lower() in name.lower()), None)
    if chosen:
        st.session_state["set"] = st.session_state["batch"] = chosen
    if q.get("case"):
        hit = next((c for c in sets[chosen or next(iter(sets))]() if q["case"].lower() in c.lower()), None)
        if hit:
            st.session_state["case"] = hit

with st.sidebar:
    st.caption("Team Outliers · explainable auto-claim decisions · synthetic data only")
    view = st.radio("View", ["Claim", "Review queue", "Results", "Audio lab"], key="view", horizontal=True)
    claim = base = policies = None
    what_if = {}
    use_llm = False
    if view == "Claim":
        source = st.selectbox("Claims", [*sets, NEW_CLAIM, UPLOAD_CLAIM], key="set")
        if source == NEW_CLAIM:
            claim, base, policies = new_claim_form()
        elif source == UPLOAD_CLAIM:
            st.caption("Same format as `data/synthetic-dataset/claims.json` (one claim) or `data/sample-claim/claim.json`. "
                       "Attachments are matched by file name.")
            up_claim = st.file_uploader("claim.json", type=["json"])
            up_files = st.file_uploader("Attachments (photos, estimate as PDF or text, recording)", accept_multiple_files=True)
            up_pol = st.file_uploader("policies.json (optional: the official policy register is used otherwise)", type=["json"])
            if up_claim:
                try:
                    claim = json.loads(up_claim.getvalue().decode("utf-8", errors="replace"))
                    if isinstance(claim, list) and len(claim) == 1:
                        claim = claim[0]                      # a claims.json holding a single claim
                    if isinstance(claim, dict) and isinstance(claim.get("attachments"), list):
                        claim["attachments"] = [Path(att_path(a).replace("\\", "/")).name
                                                for a in claim["attachments"] if isinstance(a, (str, dict))]
                    policies = load_policies(SYN / "policies.json")          # the official register by default
                    if up_pol:
                        extra = json.loads(up_pol.getvalue().decode("utf-8", errors="replace"))
                        policies.update({p["policy_id"]: p for p in extra if isinstance(p, dict) and "policy_id" in p})
                    base = upload_folder([up_claim, *(up_files or [])], up_files or [])
                    sent = {Path(f.name).name for f in up_files or []}
                    listed = claim.get("attachments", []) if isinstance(claim, dict) else []
                    absent = [a for a in listed if isinstance(a, str) and a not in sent]
                    if absent:
                        st.warning("Listed in claim.json but not uploaded: " + ", ".join(absent)
                                   + ". The claim is processed without them.")
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    st.error(f"Could not read the upload: {exc}")
                    claim = None
        else:
            cases = sets[source]()
            if st.session_state.get("case") not in cases:
                st.session_state["case"] = next(iter(cases))
            label = st.selectbox("Case", list(cases), key="case")
            claim, base, policies = cases[label]
        if isinstance(claim, dict):
            with st.expander("🎙️ Add a recorded statement (live)", expanded=source == REAL_VOICES):
                if live_statement.can_transcribe():
                    st.caption(f"Transcribed here by {live_statement.engines()}. Say it in Darija, French or "
                               "English; the recording stays on this computer.")
                else:
                    st.warning("No speech model on this machine: the recording is attached but not transcribed. "
                               "It is recorded as not analysed and the decision rests on the other files.")
                mic = st.audio_input("Statement", key="live_mic")
                up = st.file_uploader("or an audio file", type=[e.strip(".") for e in live_statement.AUDIO_EXT],
                                      key="live_up")
                rec = mic or up
                if rec is not None:
                    ext = Path(getattr(rec, "name", "") or "statement.wav").suffix or ".wav"
                    claim, base = live_statement.attach(claim, base, rec.getvalue(), ext)
                    st.caption(f"Attached as {claim['attachments'][-1]} to {claim['claim_id']}.")
        if claim is not None:
            with st.expander("What if… (change the file and watch the decision)"):
                what_if = {
                    "no_estimate": st.checkbox("Remove the repair estimate"),
                    "no_photos": st.checkbox("Remove the photos"),
                    "shift": st.slider("Move the incident date (days)", -400, 400, 0, step=5),
                    "factor": st.select_slider("Multiply the declared amount", [1.0, 1.3, 2.0, 5.0], value=1.0),
                }
            # Offered only when an endpoint is configured; without one the template wording is used.
            use_llm = llm.enabled() and st.toggle(
                "Reword the explanation with a language model", value=False,
                help="The model only rewrites the text. It is kept only if every citation and number checks out; "
                     "otherwise the template wording below is shown.")
            with st.expander("Raw claim form"):
                st.json(claim)
    elif view == "Review queue":
        batch = st.selectbox("Batch of claims", list(sets), key="batch")

theme.header(view)
if view == "Claim":
    demo = [(b, h, s, next((c for c in sets[s]() if needle in c), None)) for b, h, s, needle in DEMO_CASES if s in sets]
    demo = [x for x in demo if x[3]]
    if demo:
        cols = st.columns([1.5] + [2] * (len(demo) + 1), vertical_alignment="center")
        if cols[-1].button("➕ Your own claim", key="demo-own", width="stretch",
                           type="primary" if st.session_state.get("set") in (NEW_CLAIM, UPLOAD_CLAIM) else "secondary",
                           help="Type a new claim in a form, or upload a claim.json with its files, and see the decision"):
            st.session_state["goto"] = (NEW_CLAIM, None)
            st.rerun()
        cols[0].markdown('<div class="vc-eyebrow" style="white-space:nowrap">Demo in one click</div>', unsafe_allow_html=True)
        for col, (button, tip, set_name, case) in zip(cols[1:-1], demo):
            current = st.session_state.get("set") == set_name and st.session_state.get("case") == case
            if col.button(button, help=tip, key=f"demo-{case}", width="stretch", type="primary" if current else "secondary"):
                st.session_state["goto"] = (set_name, case)
                st.rerun()
    if claim is None:
        st.info("Upload a claim.json in the sidebar to start, with its photos and its repair estimate. "
                f"No JSON at hand? Choose **{NEW_CLAIM}** in the sidebar and type the claim instead.")
    else:
        if str(claim.get("claim_id", "")).startswith(("CLM-DAR-001", "REAL-")):
            st.caption("This file's photo and repair estimate show the **left side**. Name another zone in the "
                       "statement and the damage map shows the disagreement in orange.")
        scenario = live_statement.expected_for(claim)
        if scenario:
            st.caption(f"Real recording · {scenario['variant']} · speaker {scenario['speaker']} · {scenario['place']}. "
                       f"Scenario {scenario['scenario']} ({scenario['what']}): expected "
                       f"**{live_statement.ROUTE_TEXT.get(scenario['expected_route'], 'unknown')}**.")
        if AUDIO_REPLAY and (claim.get("attachments") and any(str(x).lower().endswith(".m4a") for x in map(att_path, claim["attachments"]))):
            st.info(audio_replay.NOTICE)
        claim_view(claim, base, policies, use_llm, what_if, uid=str(abs(hash((st.session_state.get("set"), st.session_state.get("case"))))))
elif view == "Review queue":
    queue_view(batch)
elif view == "Audio lab":
    audio_lab_view()
else:
    results_view()
