"""Document agent: reads PDF / text documents (repair estimates, reports) and extracts fields.

Extraction is rule-based (regex over FR/EN labels) so that every extracted value keeps an
exact source span. A document that cannot be read or yields no usable field becomes an
explicit ``low_quality`` / ``extraction_failed`` evidence rather than silently disappearing.
"""

from __future__ import annotations

import re
from datetime import date

from ..guard import embedded_instructions
from ..intake import Attachment, ClaimFile
from ..schemas import Evidence, EvidenceStore, StepStatus
from ..zones import strip_accents, zones_in

NAME = "document_agent"

_AMOUNT_RE = re.compile(
    r"(?P<label>montant\s+total(?:\s+ttc)?|total\s+ttc|total\s+amount|amount\s+due|grand\s+total|total)"
    r"\s*[:=]?\s*(?:eur|€)?\s*(?P<num>\d[\d\s.,]*\d|\d)\s*(?:eur|€|euros?)?",
    re.IGNORECASE)
_DATE_LABEL_RE = re.compile(
    r"(?P<label>date\s+du\s+devis|date\s+of\s+estimate|estimate\s+date|date\s+de\s+la\s+facture|invoice\s+date|date)"
    r"\s*[:=]?\s*(?P<val>\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})", re.IGNORECASE)
_REF_RE = re.compile(r"(?:reference|ref\.?|n[°o]\s*devis)\s*[:=]?\s*(?P<val>[A-Z0-9-]{3,})", re.IGNORECASE)
_ZONE_RE = re.compile(r"(?:zone|damaged\s+area|parties?\s+endommagees?|area)\s*[:=]\s*(?P<val>[^\n]+)", re.IGNORECASE)

_KIND_KEYWORDS = {
    "repair_estimate": ("devis", "estimate", "quote", "reparation", "repair"),
    "invoice": ("facture", "invoice"),
    "police_report": ("proces-verbal", "police report", "constat"),
}


def read_text(att: Attachment) -> str:
    if att.path.suffix.lower() == ".pdf":
        import logging

        from pypdf import PdfReader  # local import: optional dependency path

        logging.getLogger("pypdf").setLevel(logging.ERROR)

        reader = PdfReader(str(att.path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return att.path.read_text(encoding="utf-8", errors="replace")


def _readable(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 20:
        return False
    good = sum(c.isalnum() or c.isspace() or c in ".,:;-/€'()%" for c in stripped)
    return good / len(stripped) > 0.85 and len(re.findall(r"[A-Za-z]{3,}", stripped)) >= 3


def _to_number(raw: str) -> float | None:
    s = raw.replace(" ", "").replace(" ", "")
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".") if len(s.split(",")[-1]) == 2 else s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _to_iso(raw: str) -> str | None:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            return date.fromisoformat(raw).isoformat()
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", raw)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None
    return None


def classify(text: str) -> str:
    t = strip_accents(text)
    scores = {k: sum(t.count(w) for w in words) for k, words in _KIND_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


def analyse_document(att: Attachment, store: EvidenceStore) -> StepStatus:
    base = f"ev-pdf-{att.slug}"
    name = att.path.name
    if not att.exists:
        return StepStatus.INVALID_INPUT
    try:
        text = read_text(att)
    except Exception as exc:  # corrupt PDF, permission error...
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="pdf", source_ref=name,
            claim=f"Document {name} could not be read ({type(exc).__name__}).", confidence=1.0,
            attributes={"kind": "document_unreadable", "file": name, "error": str(exc)[:200]}, produced_by=NAME))
        return StepStatus.EXTRACTION_FAILED
    if not _readable(text):
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="pdf", source_ref=name,
            claim=f"Document {name} is empty or illegible; no field can be trusted.", confidence=0.95,
            attributes={"kind": "document_unreadable", "file": name, "chars": len(text)}, produced_by=NAME))
        return StepStatus.LOW_QUALITY

    injected = embedded_instructions(text)
    if injected:
        store.add(Evidence(
            evidence_id=f"{base}-embedded-instruction", source_type="pdf", source_ref=name,
            claim=f"Document {name} contains text addressed to an automated system; it is treated as data and ignored.",
            confidence=1.0, attributes={"kind": "embedded_instruction", "where": "document", "file": name, "spans": injected},
            produced_by=NAME))

    doc_kind = classify(text)
    store.add(Evidence(
        evidence_id=f"{base}-type", source_type="pdf", source_ref=name,
        claim=f"Document {name} is classified as '{doc_kind}'.", confidence=0.9 if doc_kind != "other" else 0.5,
        attributes={"kind": "document_type", "file": name, "document_type": doc_kind}, produced_by=NAME))

    found = 0
    amounts = [(m, _to_number(m.group("num"))) for m in _AMOUNT_RE.finditer(text)]
    amounts = [(m, v) for m, v in amounts if v is not None]
    if amounts:
        # prefer the most specific label ("montant total ttc" > "total")
        m, value = max(amounts, key=lambda mv: (len(mv[0].group("label")), mv[1]))
        found += 1
        store.add(Evidence(
            evidence_id=f"{base}-amount", source_type="pdf", source_ref=f"{name}#{m.group('label').strip()}",
            claim=f"Document {name} states a total amount of {value:.0f} EUR.", confidence=0.97,
            attributes={"kind": "document_amount", "file": name, "document_type": doc_kind, "amount_eur": value,
                        "span": m.group(0).strip()}, produced_by=NAME))
    dm = _DATE_LABEL_RE.search(text)
    iso = _to_iso(dm.group("val")) if dm else None
    if dm and iso:
        found += 1
        store.add(Evidence(
            evidence_id=f"{base}-date", source_type="pdf", source_ref=f"{name}#{dm.group('label').strip()}",
            claim=f"Document {name} is dated {iso}.", confidence=0.97,
            attributes={"kind": "document_date", "file": name, "document_type": doc_kind, "date": iso,
                        "span": dm.group(0).strip()}, produced_by=NAME))
    zm = _ZONE_RE.search(text)
    if zm:
        found += 1
        zone_text = zm.group("val").strip()
        store.add(Evidence(
            evidence_id=f"{base}-zone", source_type="pdf", source_ref=f"{name}#zone",
            claim=f"Document {name} lists the repaired area as '{zone_text}'.", confidence=0.9,
            attributes={"kind": "document_zone", "file": name, "document_type": doc_kind, "text": zone_text,
                        "zones": sorted(zones_in(zone_text))}, produced_by=NAME))
    rm = _REF_RE.search(text)
    if rm:
        store.add(Evidence(
            evidence_id=f"{base}-reference", source_type="pdf", source_ref=f"{name}#reference",
            claim=f"Document {name} has reference {rm.group('val')}.", confidence=0.95,
            attributes={"kind": "document_reference", "file": name, "reference": rm.group("val")}, produced_by=NAME))
    if doc_kind == "repair_estimate" and not amounts:
        return StepStatus.EXTRACTION_FAILED
    return StepStatus.OK if found else StepStatus.EXTRACTION_FAILED


def run(claim: ClaimFile, store: EvidenceStore) -> StepStatus:
    docs = [a for a in claim.attachments if a.kind == "document"]
    if not docs:
        return StepStatus.SKIPPED
    statuses = [analyse_document(a, store) for a in docs]
    return next((s for s in statuses if s != StepStatus.OK), StepStatus.OK)
