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
from vericlaim.orchestrator import process_claim  # noqa: E402
from app import audio_replay  # noqa: E402
from app.audio_lab import audio_lab_view  # noqa: E402

AUDIO_REPLAY = audio_replay.install()

st.set_page_config(page_title="VeriClaim · Outliers", page_icon="🛡️", layout="wide")

SYN = ROOT / "data/synthetic-dataset"
SAMPLE = ROOT / "data/sample-claim"
AUDIO = ROOT / "data/audio-claims"
GEN = ROOT / "data/generated"
VEHIDE_VAL = ROOT / "data/vehide/yolo/images/val"
DEFAULT_WEIGHTS = ROOT / "runs/vehide/weights/best.pt"
IMAGE_EXT = (".svg", ".png", ".jpg", ".jpeg", ".webp", ".bmp")

if not os.environ.get("VERICLAIM_VISION_WEIGHTS") and DEFAULT_WEIGHTS.exists():
    os.environ["VERICLAIM_VISION_WEIGHTS"] = str(DEFAULT_WEIGHTS)   # local model, when it has been trained

ROUTE = {
    "automatic": ("Automatic decision", "#1a7f4b", "#e7f6ee"),
    "human_review": ("Human review", "#b25e00", "#fff3e0"),
    "fraud_review": ("Fraud review", "#b3261e", "#fdeceb"),
}
DECISION = {"covered": "Covered", "not_covered": "Not covered", "undetermined": "No automatic decision"}
STEP_LABEL = {
    "intake_validation": "Intake", "form_agent": "Form", "policy_agent": "Policy", "document_agent": "Documents",
    "image_agent": "Photos", "audio_agent": "Statement", "contract_rag": "Clauses", "consistency_audit": "Consistency", "fraud_scoring": "Fraud score",
    "arbiter": "Blind arbiter", "citation_validation": "Citation check", "llm_explanation": "LLM wording",
}
SOURCE_ICON = {"form": "📝", "contract": "📄", "pdf": "🧾", "image": "📷", "audio": "🎙️"}

st.markdown("""
<style>
.block-container {padding-top: 3.6rem;}
.vc-banner {border-radius: 12px; padding: 16px 22px; margin-bottom: 10px; border-left: 8px solid;}
.vc-banner h2 {margin: 0; padding: 0; font-size: 1.55rem;}
.vc-banner p {margin: 4px 0 0 0; font-size: 1.0rem;}
.vc-chip {display: inline-block; border-radius: 999px; padding: 3px 12px; margin: 2px 4px 2px 0; font-size: 0.82rem;
          border: 1px solid rgba(128,128,128,.35);}
.vc-ok {background: #e7f6ee; color: #14633b;} .vc-warn {background: #fff3e0; color: #8a4a00;}
.vc-bad {background: #fdeceb; color: #8f1d17;} .vc-skip {background: #eeeeee; color: #555;}
.vc-src {border: 1px solid rgba(128,128,128,.35); border-radius: 10px; padding: 12px 14px; margin: 6px 0 12px 0;
         background: rgba(128,128,128,.06);}
.vc-doc {font-family: ui-monospace, Consolas, monospace; font-size: 0.85rem; white-space: pre-wrap;
         background: #fbfbf7; color: #222; border-radius: 8px; padding: 10px 12px; border: 1px solid #ddd;}
.vc-doc mark {background: #ffe066; padding: 1px 2px;}
.vc-gauge {position: relative; height: 26px; border-radius: 13px; overflow: hidden;
           background: linear-gradient(90deg,#cfeedd 0%,#cfeedd 30%,#ffe2b8 30%,#ffe2b8 60%,#f8c9c5 60%,#f8c9c5 100%);}
.vc-needle {position: absolute; top: -3px; width: 4px; height: 32px; background: #111; border-radius: 2px;}
.vc-bar {height: 12px; border-radius: 6px; background: #b3261e;}
</style>""", unsafe_allow_html=True)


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


def case_sets() -> dict:
    sets = {"Official cases": official_cases, "Perturbed official cases (330)": perturbed_cases}
    if (AUDIO / "claims.json").exists():
        sets["Recorded statements (audio)"] = audio_cases
    if real_photo_cases():
        sets["Real photos (local vision model)"] = real_photo_cases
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
        cls = {"ok": "vc-ok", "skipped": "vc-skip", "needs_human_review": "vc-warn", "low_quality": "vc-warn"}.get(s["status"], "vc-bad")
        note = "" if s["status"] == "ok" else f" · {s['status'].replace('_', ' ')}"
        chips.append(f'<span class="vc-chip {cls}">{STEP_LABEL.get(s["step"], s["step"])}{note}</span>')
    st.markdown(" → ".join(chips), unsafe_allow_html=True)


def banner(d: dict):
    label, colour, bg = ROUTE[d["route"]]
    amount = "" if d["eligible_amount_eur"] is None or d["decision"] != "covered" else f" · {d['eligible_amount_eur']:,.0f} EUR payable"
    st.markdown(f'<div class="vc-banner" style="border-color:{colour};background:{bg};color:#1c1c1c">'
                f'<h2>{DECISION[d["decision"]]}{amount}</h2><p><b style="color:{colour}">{label}</b> · claim {html.escape(str(d["claim_id"]))}'
                f' · fraud score {d["fraud_score"]:.2f} ({d["fraud_risk"]})</p></div>', unsafe_allow_html=True)


def fraud_panel(full: dict, ctx: dict):
    fr = full["fraud"]
    st.markdown(f"**Fraud score {fr['score']:.2f}** · {fr['level']} · below {FRAUD_MEDIUM:.2f} automatic, "
                f"{FRAUD_MEDIUM:.2f} to {FRAUD_HIGH:.2f} human review, {FRAUD_HIGH:.2f} and above fraud review")
    st.markdown(f'<div class="vc-gauge"><div class="vc-needle" style="left:calc({min(fr["score"], 1) * 100:.1f}% - 2px)"></div></div>',
                unsafe_allow_html=True)
    if not fr["signals"]:
        st.success("No fraud signal on this claim.")
    else:
        product = " × ".join(f"(1 − {s['weight']:.2f})" for s in fr["signals"])
        st.caption(f"Signals are combined as independent clues: score = 1 − {product} = {fr['score']:.2f}. "
                   "A signal is a reason to look, never proof of fraud (clause C-04).")
        for i, s in enumerate(fr["signals"]):
            a, b = st.columns([1, 3])
            a.markdown(f"**+{s['weight']:.2f}** `{s['code']}`")
            a.markdown(f'<div class="vc-bar" style="width:{max(4, s["weight"] * 200):.0f}%"></div>', unsafe_allow_html=True)
            with b:
                st.write(s["description"])
                citations(s["evidence_ids"], f"sig-{ctx['uid']}-{i}", ctx)
    cons = full["consistency"]
    st.markdown(f"**Cross-source consistency:** `{cons['status']}`")
    for i in cons["issues"]:
        st.markdown(f"- *{i['severity']}* · {i['description']}")
    if full["missing_evidence"]:
        st.warning("Missing evidence: " + ", ".join(m.replace("_", " ") for m in full["missing_evidence"])
                   + ". Missing evidence is not treated as fraud (clause C-03).")


# ------------------------------------------------------------------------------ claim view
def claim_view(claim, base, policies, use_llm, what_if, uid):
    baseline = None
    if any(v not in (False, 0, 1.0) for v in what_if.values()):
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
        st.info(f"What-if active. Original file: **{DECISION[b['decision']]}**, {ROUTE[b['route']][0].lower()}, fraud score "
                f"{b['fraud_score']:.2f}. After the change: **{DECISION[d['decision']]}**, {ROUTE[d['route']][0].lower()}, "
                f"fraud score {d['fraud_score']:.2f}.")
    pipeline_strip(res["trace"])
    st.caption(f"{len(full['evidences'])} pieces of evidence · {len(full['clauses'])} clauses retrieved · "
               f"{res['latency_ms']:.0f} ms · EvidenceStore schema {'valid' if res['schema_valid'] else 'INVALID'} · "
               "the arbiter read the EvidenceStore only, never the files")
    if res["intake_issues"]:
        st.warning("Intake: " + "; ".join(f"{i['code'].replace('_', ' ')} ({i['severity']})" for i in res["intake_issues"]))

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Why this decision")
        if res["llm"].get("used"):
            st.write(d["explanation"])
        for n, r in enumerate(d["reasons"]):
            st.markdown(f"**{n + 1}. {r['code'].replace('_', ' ').capitalize()}.** {r['text']}")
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
        st.markdown(f"**{inc.get('type', 'incident')}** on **{inc.get('date', '?')}** · declared amount **{amount} EUR**  \n"
                    f"“{inc.get('description', '')}”")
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
        rows = [{"cited": "✅" if e["evidence_id"] in cited else "", "evidence_id": e["evidence_id"],
                 "source": f"{SOURCE_ICON.get(e['source_type'], '')} {e['source_type']}", "where": e["source_ref"],
                 "what it says": e["claim"], "confidence": e["confidence"]} for e in full["evidences"]]
        st.caption("Select a row to see where the evidence comes from.")
        sel = st.dataframe(rows, width="stretch", hide_index=True, on_select="rerun", selection_mode="single-row", key=f"evtab-{uid}")
        if sel.selection.rows:
            show_source(rows[sel.selection.rows[0]]["evidence_id"], ctx)
    with tabs[2]:
        for c in full["clauses"]:
            mark = "✅ cited" if c["clause_id"] in d["citations"] else "retrieved, not cited"
            st.markdown(f"**{c['clause_id']} · {c['title']}** · {mark} · retrieval score {c['score']:.2f}  \n{c['text']}")
    with tabs[3]:
        st.caption("Draft only. A handler validates it before anything is sent.")
        st.text_area("Letter", res["letter"], height=260, label_visibility="collapsed", key=f"letter-{uid}")
        st.download_button("Download letter", res["letter"], f"{d['claim_id']}-letter.txt", key=f"dl-letter-{uid}")
    with tabs[4]:
        st.dataframe(res["trace"], width="stretch", hide_index=True)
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
    c[0].metric("Claims received", n)
    c[1].metric("Decided automatically", count("automatic"), f"{100 * count('automatic') / max(1, n):.0f}%", delta_color="off")
    c[2].metric("Human review", count("human_review"))
    c[3].metric("Fraud review", count("fraud_review"))
    c[4].metric("Mean time per claim", f"{sum(x.get('ms', 0) for x in rows) / max(1, n):.0f} ms")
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
    c[0].metric("Decision and route correct", pct(h["decision_and_route_accuracy"]), ci(h["decision_and_route_ci95"]), delta_color="off")
    c[1].metric("Fraud-review recall", pct(h["fraud_review"]["recall"]), ci(h["fraud_review_recall_ci95"]), delta_color="off")
    c[2].metric("Decisions with an invalid citation", pct(h["invalid_citation_rate"]))
    c[3].metric("Perturbed official claims that hold", f"{pm['passed']} / {pm['n_cases']}", f"{pm['n_perturbation_types']} kinds of perturbation",
                delta_color="off")
    a, b = st.columns(2)
    chart = ROOT / "results/fraud_score_distribution.png"
    if chart.exists():
        a.image(str(chart), caption="Fraud score by expected route (hold-out and perturbations)")
    vis = ROOT / "results/vision_metrics.json"
    if vis.exists():
        v = json.loads(vis.read_text(encoding="utf-8"))
        b.markdown(f"**Vision model on VehiDE** ({v.get('model', 'yolo')}, {v.get('val_images', '?')} validation photos)")
        b.dataframe([{"damage class": k.replace("_", " "), "mAP50": round(x, 2)} for k, x in v.get("per_class_mAP50", {}).items()],
                    hide_index=True, width="stretch")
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
    st.markdown("## 🛡️ VeriClaim")
    st.caption("Team Outliers · explainable auto-claim decisions · synthetic data only")
    view = st.radio("View", ["Claim", "Review queue", "Results", "Audio lab"], key="view", horizontal=True)
    claim = base = policies = None
    what_if = {}
    use_llm = False
    if view == "Claim":
        source = st.selectbox("Claims", [*sets, "Upload a claim"], key="set")
        if source == "Upload a claim":
            up_claim = st.file_uploader("claim.json", type=["json"])
            up_pol = st.file_uploader("policies.json (optional if the policy is embedded)", type=["json"])
            up_files = st.file_uploader("Attachments (svg, png, jpg, pdf, txt)", accept_multiple_files=True)
            if up_claim:
                tmp = Path(tempfile.mkdtemp(prefix="vericlaim-"))
                for f in up_files or []:
                    (tmp / Path(f.name).name).write_bytes(f.getvalue())
                try:
                    claim = json.loads(up_claim.getvalue())
                    if isinstance(claim, dict) and isinstance(claim.get("attachments"), list):
                        claim["attachments"] = [Path(att_path(a)).name for a in claim["attachments"] if isinstance(a, (str, dict))]
                    policies = {p["policy_id"]: p for p in json.loads(up_pol.getvalue())} if up_pol else {}
                    base = tmp
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"Could not read the upload: {exc}")
                    claim = None
        else:
            cases = sets[source]()
            if st.session_state.get("case") not in cases:
                st.session_state["case"] = next(iter(cases))
            label = st.selectbox("Case", list(cases), key="case")
            claim, base, policies = cases[label]
        if claim is not None:
            with st.expander("What if… (change the file and watch the decision)"):
                what_if = {
                    "no_estimate": st.checkbox("Remove the repair estimate"),
                    "no_photos": st.checkbox("Remove the photos"),
                    "shift": st.slider("Move the incident date (days)", -400, 400, 0, step=5),
                    "factor": st.select_slider("Multiply the declared amount", [1.0, 1.3, 2.0, 5.0], value=1.0),
                }
            use_llm = st.toggle("LLM wording (needs LLM_* in .env)", value=False)
            with st.expander("Raw claim form"):
                st.json(claim)
    elif view == "Review queue":
        batch = st.selectbox("Batch of claims", list(sets), key="batch")

if view == "Claim":
    if claim is None:
        st.title("VeriClaim")
        st.info("Upload a claim.json in the sidebar to start.")
    else:
        if AUDIO_REPLAY and (claim.get("attachments") and any(str(x).lower().endswith(".m4a") for x in map(att_path, claim["attachments"]))):
            st.info(audio_replay.NOTICE)
        claim_view(claim, base, policies, use_llm, what_if, uid=str(abs(hash((st.session_state.get("set"), st.session_state.get("case"))))))
elif view == "Review queue":
    st.title("Review queue")
    queue_view(batch)
elif view == "Audio lab":
    audio_lab_view()
else:
    st.title("Results")
    results_view()
