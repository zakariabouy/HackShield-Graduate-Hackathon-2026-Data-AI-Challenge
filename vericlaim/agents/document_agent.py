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
MAX_PDF_PAGES = 50          # an estimate or a report is a few pages; the rest is not read
MAX_TEXT_CHARS = 500_000

_AMOUNT_RE = re.compile(
    r"(?P<label>montant\s+total(?:\s+ttc)?|net\s+[aà]\s+payer(?:\s+ttc)?|total\s+[aà]\s+payer(?:\s+ttc)?|montant\s+[aà]\s+r[eé]gler"
    r"|total\s+g[eé]n[eé]ral(?:\s+ttc)?|total\s+ttc|total\s+amount|amount\s+(?:due|payable)|balance\s+due|total\s+due"
    r"|grand\s+total|total)"
    r"\s*[:=]?\s*(?:eur|€)?\s*(?P<num>\d[\d\s.,]*\d|\d)\s*(?:eur|€|euros?)?",
    re.IGNORECASE)
_DATE_LABEL_RE = re.compile(
    r"(?P<label>date\s+du\s+devis|date\s+of\s+estimate|estimate\s+date|date\s+de\s+la\s+facture|invoice\s+date|date)"
    r"\s*[:=]?\s*(?P<val>\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})", re.IGNORECASE)
_MONTHS = {m: i for i, names in enumerate((
    ("janvier", "january", "jan"), ("fevrier", "february", "feb", "fev"), ("mars", "march", "mar"), ("avril", "april", "apr", "avr"),
    ("mai", "may"), ("juin", "june", "jun"), ("juillet", "july", "jul"), ("aout", "august", "aug"),
    ("septembre", "september", "sept", "sep"), ("octobre", "october", "oct"), ("novembre", "november", "nov"),
    ("decembre", "december", "dec")), start=1) for m in names}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
# "le 6 octobre 2026", "6 October 2026", "October 6, 2026", and plain numeric dates, with no label.
_FREE_DATE_RE = re.compile(
    rf"\b(?P<d1>\d{{1,2}})(?:er|st|nd|rd|th)?\s+(?P<m1>{_MONTH_NAMES})\.?\s+(?P<y1>\d{{4}})\b"
    rf"|\b(?P<m2>{_MONTH_NAMES})\.?\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y2>\d{{4}})\b"
    r"|\b(?P<iso>\d{4}-\d{2}-\d{2})\b|(?<![\d/.-])(?P<dmy>\d{1,2}[/.-]\d{1,2}[/.-]\d{4})(?![\d/-]|\.\d)", re.IGNORECASE)


def free_dates(text: str) -> list[tuple[str, str]]:
    """(ISO date, matched text) for every date written anywhere in ``text``, in order."""
    out = []
    for m in _FREE_DATE_RE.finditer(strip_accents(text)):
        if m.group("iso") or m.group("dmy"):
            iso = _to_iso(m.group("iso") or m.group("dmy"))
        else:
            day, month, year = (m.group("d1") or m.group("d2")), (m.group("m1") or m.group("m2")), (m.group("y1") or m.group("y2"))
            try:
                iso = date(int(year), _MONTHS[month.lower()], int(day)).isoformat()
            except ValueError:
                iso = None
        if iso:
            out.append((iso, m.group(0)))
    return out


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
        pages = [reader.pages[i] for i in range(min(len(reader.pages), MAX_PDF_PAGES))]
        return "\n".join((page.extract_text() or "") for page in pages)[:MAX_TEXT_CHARS]
    with open(att.path, "rb") as fh:
        return fh.read(MAX_TEXT_CHARS * 4).decode("utf-8", errors="replace")[:MAX_TEXT_CHARS]


def hidden_text(att: Attachment) -> str:
    """PDF metadata (title, subject, keywords, author), for the untrusted-content guard only."""
    if att.path.suffix.lower() != ".pdf":
        return ""
    try:
        from pypdf import PdfReader

        meta = PdfReader(str(att.path)).metadata or {}
        return "\n".join(str(v)[:5000] for v in list(meta.values())[:40])
    except Exception:
        return ""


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

    injected = embedded_instructions(text) or embedded_instructions(hidden_text(att))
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
    loose = sorted({d for d, _ in free_dates(text)}) if not (dm and iso) else []
    if len(loose) == 1:
        # No labelled date ("Fait a Casablanca, le 6 octobre 2026"): the only date written in the
        # document is taken as its date, with a lower confidence. Several different dates: none is chosen.
        found += 1
        span = next(s for d, s in free_dates(text) if d == loose[0])
        store.add(Evidence(
            evidence_id=f"{base}-date", source_type="pdf", source_ref=f"{name}#date",
            claim=f"Document {name} is dated {loose[0]}.", confidence=0.85,
            attributes={"kind": "document_date", "file": name, "document_type": doc_kind, "date": loose[0],
                        "span": span, "unlabelled": True}, produced_by=NAME))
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
