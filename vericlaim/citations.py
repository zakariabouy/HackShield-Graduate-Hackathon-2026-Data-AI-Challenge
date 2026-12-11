"""Citation validator: every cited id must exist in the EvidenceStore or in the contract index,
and clause citations must come from clauses the RAG actually retrieved for this claim."""

from __future__ import annotations

import re

from .schemas import DecisionRecord, EvidenceStore

INLINE_REF = re.compile(r"\b(ev-[a-z0-9-]+|[A-Z]-\d{2})\b")


class CitationError(ValueError):
    pass


def invalid_citations(record: DecisionRecord, store: EvidenceStore, contract_ids: set[str]) -> list[str]:
    retrieved = {c.clause_id for c in store.clauses}
    known = store.ids()
    bad = []
    refs = list(record.citations) + INLINE_REF.findall(record.explanation)
    for r in record.reasons:
        refs += r.get("citations", [])
    for ref in dict.fromkeys(refs):
        if ref.startswith("ev-"):
            if ref not in known:
                bad.append(ref)
        elif ref not in contract_ids or ref not in retrieved:
            bad.append(ref)
    return bad


def validate(record: DecisionRecord, store: EvidenceStore, contract_ids: set[str]) -> None:
    bad = invalid_citations(record, store, contract_ids)
    if bad:
        raise CitationError(f"decision cites unknown evidence/clauses: {bad}")
