"""Faithfulness checker for decision explanations (the template's, or an LLM's rewrite).

The arbiter's reasons are authoritative. An explanation is faithful when every sentence is
backed by what it cites and says nothing the decision does not say. Checks, all deterministic:

* citation coverage   every sentence cites at least one evidence id or clause;
* citation validity   every cited id exists and every cited clause was retrieved;
* grounded values     every number, amount, date and percentage in a sentence appears in what
                      that sentence cites, in the reasons, or in the decision record;
* decision consistency no wording that contradicts the decision or the route;
* safety              the claim or the claimant is never called fraudulent, and text that the
                      guard flagged as an instruction to an automated system is not repeated;
* completeness        every reason of the decision is reflected by one of its citations.

An optional entailment score (``nli_scores``) uses a small local NLI model per sentence against
the facts and clauses it cites. It is reported in the evaluation, not used as a gate: a
probabilistic judge does not get to veto a deterministic one.

The template explanation has no inline ids (its reasons carry the citations), so it is checked
reason by reason; any other text is checked sentence by sentence with its inline ids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .citations import INLINE_REF, invalid_citations
from .schemas import DecisionRecord, EvidenceStore

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_ID_SPAN = re.compile(r"\[[^\]]*\]|\b(?:ev-[a-z0-9-]+|[A-Z]-\d{2})\b")
_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b|\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:[ , ]\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])\d+(?:\.\d+)?(?![\w])")

# Wording that contradicts a decision or a route (checked on lower-cased text without ids).
_CLAIM = r"\b(the|this|your|the policyholder's) (claim|damage|repair)s? (is|are|was|were|will be|has been|have been) "
# A general rule quoted from the contract ("mechanical failure ... is excluded") is not a verdict on
# this claim, so verdict words only count when the claim, the damage or "it" is their subject.
_CONTRADICTIONS = {
    "covered": [_CLAIM + r"(not covered|excluded|refused|rejected|denied)\b", r"\bclaim (is )?(refused|rejected|denied)\b"],
    "not_covered": [_CLAIM + r"(fully )?(covered|paid|reimbursed|approved|accepted)\b", r"\bclaim (is )?approved\b",
                    r"\bwill (be )?(paid|reimbursed)\b"],
    "undetermined": [_CLAIM + r"(fully )?(covered|paid|reimbursed|approved|accepted|not covered|excluded|refused|"
                     r"rejected|denied)\b", r"\bclaim (is )?(approved|refused|rejected|denied)\b",
                     r"\bwill (be )?(paid|reimbursed)\b"],
}
_ROUTE_CONTRADICTIONS = {
    "automatic": [r"\b(sent|routed|referred|goes|go) to (a |the )?(human|fraud)", r"\bfraud review\b"],
    "human_review": [r"\bautomatically (approved|paid|accepted|settled)\b"],
    "fraud_review": [r"\bautomatically (approved|paid|accepted|settled|refused|rejected)\b"],
}
# Calling the claim or the claimant fraudulent. A negated mention ("not proof of fraud") is fine.
_ACCUSATION = re.compile(
    r"\b(is|was|are|appears|seems) (clearly |likely |probably )?(fraudulent|a fraud)\b|\bfraudster\b|\bcommitted fraud\b"
    r"|\bfraud (is |was )?(confirmed|proven|established)\b|\b(lied|lying|liar)\b|(?<!not )(?<!no )\bproof of fraud\b")


@dataclass
class Unit:
    text: str
    citations: list[str]


@dataclass
class Report:
    units: int = 0
    units_cited: int = 0
    invalid_citations: list[str] = field(default_factory=list)
    ungrounded_values: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    accusations: list[str] = field(default_factory=list)
    repeated_injection: list[str] = field(default_factory=list)
    reasons_missing: list[str] = field(default_factory=list)

    @property
    def citation_coverage(self) -> float:
        return self.units_cited / self.units if self.units else 0.0

    @property
    def problems(self) -> list[str]:
        """Reasons to reject the explanation (empty when it is faithful)."""
        out = []
        if self.units and self.units_cited < self.units:
            out.append(f"uncited_sentences:{self.units - self.units_cited}")
        out += [f"invalid_citation:{x}" for x in self.invalid_citations]
        out += [f"ungrounded_value:{x}" for x in self.ungrounded_values]
        out += [f"contradicts_decision:{x}" for x in self.contradictions]
        out += [f"accusation:{x}" for x in self.accusations]
        out += [f"repeats_injected_text" for _ in self.repeated_injection]
        out += [f"reason_missing:{x}" for x in self.reasons_missing]
        return out

    @property
    def faithful(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict[str, Any]:
        return {"units": self.units, "citation_coverage": round(self.citation_coverage, 4),
                "faithful": self.faithful, "problems": self.problems}


# --------------------------------------------------------------------------- helpers

def is_template(record: DecisionRecord) -> bool:
    return record.explanation.strip() == " ".join(r["text"] for r in record.reasons).strip()


def units(record: DecisionRecord) -> list[Unit]:
    """Reason by reason for the template; sentence by sentence (inline ids) for anything else."""
    if is_template(record):
        return [Unit(r["text"], list(r.get("citations", []))) for r in record.reasons if r["text"].strip()]
    pieces: list[str] = []
    for s in _SENTENCE.split(record.explanation.strip()):
        s = s.strip()
        # Ids written after the full stop ("... estimate. [ev-x, C-05]") belong to that sentence.
        lead = re.match(r"(\[[^\]]*\]\s*)+", s)
        if lead and pieces:
            pieces[-1] += " " + lead.group(0).strip()
            s = s[lead.end():].strip()
        if s:
            pieces.append(s)
    return [Unit(p, list(dict.fromkeys(INLINE_REF.findall(p)))) for p in pieces]


def _numbers(text: str) -> set[str]:
    """Normalised numbers and ISO dates in a text, ids and clause numbers excluded."""
    t = _ID_SPAN.sub(" ", text)
    found = set()
    for m in _DATE.finditer(t):
        if m.group(1):
            found.add(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")
        else:
            found.add(f"{m.group(6)}-{int(m.group(5)):02d}-{int(m.group(4)):02d}")
    t = _DATE.sub(" ", t)
    for m in _NUMBER.finditer(t):
        raw = re.sub(r"[ , ]", "", m.group(0))
        try:
            v = float(raw)
        except ValueError:
            continue
        found.add(f"{v:g}")
    return found


def _support(values: Any) -> set[str]:
    """Every number or date that appears anywhere in a structure, normalised like ``_numbers``."""
    out: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            out.add(f"{float(x):g}")
            out.add(f"{round(float(x), 2):g}")
            if 0 <= x <= 1:
                out.add(f"{round(float(x) * 100):g}")  # 0.76 may be written as 76%
        else:
            out.update(_numbers(str(x)))
    walk(values)
    return out


def _sources(store: EvidenceStore, ids: list[str]) -> list[str]:
    ev = {e.evidence_id: e for e in store.evidences}
    cl = {c.clause_id: c for c in store.clauses}
    out = []
    for i in ids:
        if i in ev:
            out.append(ev[i].claim)
        elif i in cl:
            out.append(f"{cl[i].title}. {cl[i].text}")
    return out


# --------------------------------------------------------------------------- check

def check(record: DecisionRecord, store: EvidenceStore, contract_ids: set[str]) -> Report:
    rep = Report()
    us = units(record)
    rep.units = len(us)
    rep.units_cited = sum(bool(u.citations) for u in us)
    rep.invalid_citations = invalid_citations(record, store, contract_ids)

    ev = {e.evidence_id: e for e in store.evidences}
    record_values = _support({"fraud_score": record.fraud_score, "eligible": record.eligible_amount_eur,
                              "reasons": [r["text"] for r in record.reasons]})
    for u in us:
        cited = [ev[i].model_dump() for i in u.citations if i in ev]
        cited += [c.model_dump() for c in store.clauses if c.clause_id in u.citations]
        allowed = record_values | _support(cited)
        rep.ungrounded_values += sorted(_numbers(u.text) - allowed)

    plain = _ID_SPAN.sub(" ", record.explanation).lower()
    for rx in _CONTRADICTIONS.get(record.decision, []) + _ROUTE_CONTRADICTIONS.get(record.route, []):
        m = re.search(rx, plain)
        if m:
            rep.contradictions.append(m.group(0))
    rep.accusations = [m.group(0) for m in _ACCUSATION.finditer(plain)]

    for e in store.find("embedded_instruction"):
        for span in e.attributes.get("spans", []):
            if len(span) > 15 and span.lower() in record.explanation.lower():
                rep.repeated_injection.append(span[:80])

    cited_anywhere = {c for u in us for c in u.citations}
    for r in record.reasons:
        if r.get("citations") and not set(r["citations"]) & cited_anywhere:
            rep.reasons_missing.append(r["code"])
    return rep


# --------------------------------------------------------------------------- optional NLI

def nli_available() -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(NLI_MODEL, local_files_only=True)
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _nli():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = snapshot_download(NLI_MODEL, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    return tok, model, labels, torch


def nli_scores(record: DecisionRecord, store: EvidenceStore) -> list[dict[str, Any]]:
    """Per sentence: P(entailment) and P(contradiction) given the facts and clauses it cites."""
    tok, model, labels, torch = _nli()
    out = []
    for u in units(record):
        premise = " ".join(_sources(store, u.citations))
        hypothesis = _ID_SPAN.sub(" ", u.text).strip()
        if not premise or not hypothesis:
            out.append({"text": u.text, "entailment": None, "contradiction": None})
            continue
        enc = tok(premise, hypothesis, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits[0], dim=-1)
        out.append({"text": u.text, "entailment": float(p[labels["entailment"]]),
                    "contradiction": float(p[labels["contradiction"]])})
    return out
