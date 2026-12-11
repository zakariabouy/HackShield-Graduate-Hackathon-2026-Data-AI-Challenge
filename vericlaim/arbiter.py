"""Blind arbiter: decides from the EvidenceStore ONLY (no file paths, no raw documents).

The decision itself is a deterministic rule table so it is reproducible and auditable.
Each rule names the clause topic it depends on; the clause is taken from the RAG hits stored
in the EvidenceStore, never hard-coded. If a needed clause was not retrieved, the arbiter
cannot justify an automatic decision and routes to a human.
"""

from __future__ import annotations

from .analysis import FRAUD_HIGH, Facts, required_evidence
from .contract_rag import tokenize
from .schemas import ClauseHit, DecisionRecord, EvidenceStore, StepStatus

# incident type -> coverage line that must be in the policy
COVERAGE_FOR_TYPE = {
    "collision": "collision_damage", "theft": "theft", "glass": "glass",
    "vandalism": "collision_damage", "mechanical_failure": "mechanical_breakdown",
}
EXCLUDED_TYPES = {"mechanical_failure"}  # excluded from collision_damage (clause retrieved by RAG)
MIN_AUTO_CONFIDENCE = 0.70


def _clause(store: EvidenceStore, topic: str, incident_type: str | None = None) -> ClauseHit | None:
    """Clause retrieved for a topic. For coverage/exclusion it must also be about this incident type."""
    hit = next((c for c in store.clauses if c.query.startswith(f"[{topic}]")), None)
    if hit is None:
        return None
    if topic in ("coverage", "exclusion") and incident_type:
        words = set(tokenize(incident_type.replace("_", " ")))
        if not words & set(tokenize(hit.title + " " + hit.text)):
            return None
    return hit


def decide(store: EvidenceStore) -> DecisionRecord:
    f = Facts(store)
    fraud = store.fraud
    cites: list[str] = []
    reasons: list[dict] = []

    def cite(*ids):
        for i in ids:
            if i and i not in cites:
                cites.append(i)

    def reason(code, text, *ids):
        reasons.append({"code": code, "text": text, "citations": [i for i in ids if i]})
        cite(*ids)

    def record(decision, route, eligible=None, confidence=0.5, status=StepStatus.OK):
        injected = store.find("embedded_instruction")
        if injected:
            where = ", ".join(dict.fromkeys(e.attributes.get("file") or "the declaration" for e in injected))
            reason("observation", f"Text addressed to an automated system was found in {where}. It is treated as data "
                   "and had no effect on this decision; a handler may want to look at it.",
                   *[e.evidence_id for e in injected])
        conf = round(max(0.0, min(1.0, confidence)), 3)
        return DecisionRecord(
            claim_id=store.claim_id, decision=decision, route=route,
            fraud_score=fraud.score if fraud else 0.0,
            fraud_risk=fraud.level if fraud else "unknown",
            fraud_signals=[s.description for s in fraud.signals] if fraud else [],
            eligible_amount_eur=eligible, citations=cites or ["ev-none"], confidence=conf,
            needs_human_review=route != "automatic",
            explanation=" ".join(r["text"] for r in reasons), reasons=reasons, status=status)

    ev_id = lambda e: e.evidence_id if e else None  # noqa: E731
    evidence_clause = _clause(store, "evidence")

    # 1. Unusable claim file -> human, explicitly flagged.
    blocking = store.find("intake_blocking")
    if blocking:
        reason("invalid_input", f"{blocking[0].claim} No decision can be made automatically.",
               blocking[0].evidence_id, ev_id(f.desc_ev), evidence_clause.clause_id if evidence_clause else None)
        return record("undetermined", "human_review", confidence=0.0, status=StepStatus.INVALID_INPUT)
    if not f.coverage_ev or not f.date_ev or not f.type_ev:
        missing = [n for n, e in (("policy", f.coverage_ev), ("incident date", f.date_ev), ("incident type", f.type_ev)) if not e]
        reason("invalid_input", f"The claim file is incomplete ({', '.join(missing)} missing); no decision can be made.",
               ev_id(f.date_ev), ev_id(f.desc_ev), evidence_clause.clause_id if evidence_clause else None)
        return record("undetermined", "human_review", confidence=0.0, status=StepStatus.INVALID_INPUT)

    itype = f.incident_type
    coverage = set(f.coverage_ev.attributes.get("coverage", []))
    needed = COVERAGE_FOR_TYPE.get(itype)

    # 2. Exclusions first: they do not depend on fraud or on damage evidence.
    if itype in EXCLUDED_TYPES and needed not in coverage:
        excl = _clause(store, "exclusion", itype)
        if excl:
            reason("exclusion", f"A {itype.replace('_', ' ')} is excluded under clause {excl.clause_id} "
                   f"('{excl.title}') and the policy has no {needed} cover.",
                   f.type_ev.evidence_id, ev_id(f.desc_ev), f.coverage_ev.evidence_id, excl.clause_id)
            return record("not_covered", "automatic", eligible=0.0, confidence=0.95)

    cov_clause = _clause(store, "coverage", itype)
    mech_clause = next((c for c in store.clauses if "mechanical failure" in c.text.lower()), None)
    if needed is None or cov_clause is None:
        reason("no_clause", f"No contract clause was retrieved that governs a '{itype}' incident; a handler must decide.",
               f.type_ev.evidence_id, f.coverage_ev.evidence_id,
               evidence_clause.clause_id if evidence_clause else None)
        return record("undetermined", "human_review", confidence=0.3, status=StepStatus.NEEDS_HUMAN_REVIEW)

    # 3. Policy scope: period and coverage line.
    if f.period_ev and f.period_ev.attributes.get("active_at_incident") is False:
        reason("policy_inactive", f"The incident date is outside the policy period, so clause {cov_clause.clause_id} does not apply.",
               f.date_ev.evidence_id, f.period_ev.evidence_id, cov_clause.clause_id)
        return record("not_covered", "automatic", eligible=0.0, confidence=0.95)
    if needed not in coverage:
        reason("not_in_policy", f"The policy does not include {needed} cover required by clause {cov_clause.clause_id}.",
               f.type_ev.evidence_id, f.coverage_ev.evidence_id, cov_clause.clause_id)
        return record("not_covered", "automatic", eligible=0.0, confidence=0.93)

    # 4. Fraud review: contradictions are escalated, never auto-declined (C-04).
    fraud_clause = _clause(store, "fraud")
    if fraud and fraud.score >= FRAUD_HIGH:
        sig_ids = [i for s in fraud.signals for i in s.evidence_ids]
        reason("fraud_review", f"Material contradictions were found (fraud score {fraud.score:.2f}); per clause "
               f"{fraud_clause.clause_id if fraud_clause else 'C-04'} the claim goes to fraud review. "
               "These signals are not proof of fraud.", *sig_ids, fraud_clause.clause_id if fraud_clause else None)
        reason("coverage_context", f"Coverage under clause {cov_clause.clause_id} requires damage consistent with the declared event; this is not established.",
               f.coverage_ev.evidence_id, cov_clause.clause_id)
        return record("undetermined", "fraud_review", confidence=0.6, status=StepStatus.NEEDS_HUMAN_REVIEW)

    # 5. Missing / unusable evidence -> human review (C-03), no conclusion invented.
    missing = required_evidence(store)
    if missing:
        present = [e.evidence_id for e in f.images + f.bad_images + f.bad_docs] + [ev_id(f.desc_ev), ev_id(f.claimed_ev)]
        reason("missing_evidence", f"Required evidence is missing or unusable ({', '.join(missing)}). Under clause "
               f"{evidence_clause.clause_id if evidence_clause else 'C-03'} this requires human review and does not indicate fraud.",
               *present, evidence_clause.clause_id if evidence_clause else None)
        for i in (store.consistency.issues if store.consistency else []):
            # A zone or scope mismatch is a doubt about "damage consistent with the declared
            # event", which is the condition of the coverage clause: cite it as well.
            about_consistency = i.code.startswith("zone_mismatch") or i.code == "document_scope_mismatch"
            reason("observation", f"Also noted for the handler: {i.description}", *i.evidence_ids,
                   cov_clause.clause_id if about_consistency else None,
                   mech_clause.clause_id if mech_clause and i.code == "mechanical_in_collision_claim" else None)
        return record("undetermined", "human_review", confidence=0.4, status=StepStatus.NEEDS_HUMAN_REVIEW)

    # 6. Remaining doubts. Material contradiction -> fraud review (C-04, literal reading);
    #    any other unresolved inconsistency or a medium fraud score -> human review.
    issues = store.consistency.issues if store.consistency else []
    material = [i for i in issues if i.severity == "material"]
    if material:
        ids = [i for x in material for i in x.evidence_ids]
        reason("material_contradiction", "Material contradiction: " + " ".join(i.description for i in material)
               + f" Clause {fraud_clause.clause_id if fraud_clause else 'C-04'} requires a fraud review; this is not proof of fraud.",
               *ids, fraud_clause.clause_id if fraud_clause else None)
        return record("undetermined", "fraud_review", confidence=0.6, status=StepStatus.NEEDS_HUMAN_REVIEW)
    # A declared amount moderately above the estimate (minor amount_mismatch) does not block on
    # its own: the payout is computed from the estimate, not from the declared amount (C-05).
    # It still counts as a fraud signal, so together with another signal it reaches the review band.
    blocking = [i for i in issues if i.code not in ("document_scope_mismatch", "unusable_attachment")
                and not (i.code == "amount_mismatch" and i.severity == "minor")]
    if blocking or (fraud and fraud.level == "medium"):
        ids = [i for x in blocking for i in x.evidence_ids] + [i for s in (fraud.signals if fraud else []) for i in s.evidence_ids]
        detail = " ".join(i.description for i in blocking) or f"Fraud score {fraud.score:.2f} is in the review band."
        mech = mech_clause if any(i.code == "mechanical_in_collision_claim" for i in blocking) else None
        reason("ambiguous", f"Unresolved inconsistency, a handler must check it: {detail} "
               f"(clause {cov_clause.clause_id} requires damage consistent with the declared event).",
               *ids, cov_clause.clause_id, mech.clause_id if mech else None)
        return record("undetermined", "human_review", confidence=0.5, status=StepStatus.NEEDS_HUMAN_REVIEW)

    key = [f.date_ev, f.estimate, *(f.damaged_images[:1] or f.images[:1]), f.coverage_ev, f.period_ev]
    confidence = min(e.confidence for e in key if e) * (1 - (fraud.score if fraud else 0) * 0.5)
    if issues:
        confidence *= 0.9 ** len(issues)
    if confidence < MIN_AUTO_CONFIDENCE:
        reason("low_confidence", f"Evidence confidence ({confidence:.2f}) is below the automatic threshold {MIN_AUTO_CONFIDENCE}.",
               *[e.evidence_id for e in key if e])
        return record("undetermined", "human_review", confidence=confidence, status=StepStatus.NEEDS_HUMAN_REVIEW)

    # 7. Covered: eligible amount = documented repair estimate - deductible (C-05).
    estimate = f.estimate.attributes["amount_eur"]
    deductible = f.deductible_ev.attributes["deductible_eur"] if f.deductible_ev else 0.0
    eligible = max(0.0, estimate - deductible)
    ded_clause = _clause(store, "deductible")
    img = f.damaged_images[0] if f.damaged_images else None
    period_txt = "within the policy period" if f.period_ev else "(policy period not stated in the file)"
    for i in issues:
        if i.code == "amount_mismatch":
            reason("observation", f"{i.description} The payout is based on the repair estimate, not on the declared amount.",
                   *i.evidence_ids)
    # A recorded statement that reached this point did not contradict the declaration (any
    # contradiction is an issue handled above). Cite what it confirms; it never decides alone.
    said = [e for e in (f.audio_date, f.audio_type, f.audio_zone if f.claim_zones else None) if e]
    if said:
        what = ", ".join(e.attributes["kind"].removeprefix("audio_").replace("_", " ") for e in said)
        reason("observation", f"The recorded statement agrees with the written declaration ({what}).",
               *[e.evidence_id for e in said], ev_id(f.date_ev))
    reason("covered", f"{itype.replace('_', ' ').capitalize()} on {f.incident_date} is {period_txt}, with "
           f"{needed} cover, and the damage is consistent with the declaration (clause {cov_clause.clause_id}).",
           f.date_ev.evidence_id, f.type_ev.evidence_id, f.period_ev.evidence_id if f.period_ev else None,
           f.coverage_ev.evidence_id, ev_id(img), cov_clause.clause_id)
    reason("amount", f"Eligible amount: repair estimate {estimate:.0f} EUR minus deductible {deductible:.0f} EUR = "
           f"{eligible:.0f} EUR (clause {ded_clause.clause_id if ded_clause else 'C-05'}).",
           f.estimate.evidence_id, ev_id(f.deductible_ev), ded_clause.clause_id if ded_clause else None)
    return record("covered", "automatic", eligible=eligible, confidence=confidence)
