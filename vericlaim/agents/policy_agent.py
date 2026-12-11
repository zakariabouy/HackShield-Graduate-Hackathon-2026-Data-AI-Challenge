"""Policy agent: reads the policy register entry and states coverage facts."""

from __future__ import annotations

from datetime import date

from ..intake import ClaimFile
from ..schemas import Evidence, EvidenceStore, StepStatus

NAME = "policy_agent"


def run(claim: ClaimFile, store: EvidenceStore) -> StepStatus:
    p = claim.policy
    if not p:
        return StepStatus.INVALID_INPUT
    pid = p.get("policy_id", "unknown")
    ref = f"policies.json#{pid}"
    coverage = list(p.get("coverage") or [])
    store.add(Evidence(
        evidence_id="ev-policy-coverage", source_type="contract", source_ref=f"{ref}/coverage",
        claim=f"Policy {pid} covers: {', '.join(coverage) or 'nothing listed'}.", confidence=1.0,
        attributes={"kind": "policy_coverage", "policy_id": pid, "coverage": coverage,
                    "product": p.get("product")}, produced_by=NAME))
    if "deductible_eur" in p:
        store.add(Evidence(
            evidence_id="ev-policy-deductible", source_type="contract", source_ref=f"{ref}/deductible_eur",
            claim=f"The policy deductible is {float(p['deductible_eur']):.0f} EUR.", confidence=1.0,
            attributes={"kind": "policy_deductible", "deductible_eur": float(p["deductible_eur"])}, produced_by=NAME))

    start, end = p.get("effective_from"), p.get("effective_to")
    if start or end:
        active = None
        tenure_days = None
        if claim.incident_date:
            d = date.fromisoformat(claim.incident_date[:10])
            s = date.fromisoformat(start) if start else date.min
            e = date.fromisoformat(end) if end else date.max
            active = s <= d <= e
            tenure_days = (d - s).days if start else None
        state = "within" if active else ("outside" if active is False else "not checkable against")
        store.add(Evidence(
            evidence_id="ev-policy-period", source_type="contract", source_ref=f"{ref}/effective_dates",
            claim=f"Policy effective from {start or '?'} to {end or '?'}; the incident date is {state} this period.",
            confidence=1.0,
            attributes={"kind": "policy_period", "effective_from": start, "effective_to": end,
                        "active_at_incident": active, "tenure_days": tenure_days}, produced_by=NAME))
    return StepStatus.OK
