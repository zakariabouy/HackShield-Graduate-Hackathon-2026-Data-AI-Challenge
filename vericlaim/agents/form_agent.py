"""Form agent: turns the declaration form into evidences (deterministic, confidence 1)."""

from __future__ import annotations

import re

from ..guard import embedded_instructions
from ..intake import ClaimFile
from ..schemas import Evidence, EvidenceStore, StepStatus
from ..zones import darija_zones, language_read, strip_accents, zones_in

NAME = "form_agent"
_MECHANICAL_WORDS = ("engine", "moteur", "gearbox", "boite de vitesse", "breakdown", "panne", "mechanical", "mecanique")
# Circumstances an insurer usually cares about but that the contract at hand does not mention.
# They never refuse a claim here (no clause to cite); they send it to a handler.
_UNREGULATED = [(label, re.compile(rx)) for label, rx in (
    ("driving licence expired, suspended or missing",
     r"(licen[cs]e|permis).{0,40}(expire|suspend|invalid|revoked|retire|annule)|unlicensed|sans permis|no (valid )?licen[cs]e"),
    ("paid or commercial use of the vehicle",
     r"\b(paid|payante?|remunere)\b|\bdelivery\b|\blivraison|\btaxi\b|\bvtc\b|ride-?hailing|commercial use|usage professionnel"),
    ("vehicle rented out", r"\b(rented|rental|loue|louee)\b|en location"),
    ("race or competition", r"\b(race|racing|rally|rallye|competition|circuit)\b|private track"),
    ("alcohol or drugs", r"alcohol|alcool|\bdrunk\b|\bivre\b|drinking|\bdrugs?\b|stupefiant"),
    ("driver not named on the policy", r"not named on the policy|non designe|unnamed driver|conducteur non declare|driven by a (friend|relative)"),
)]
_WEAK_CIRCUMSTANCE_WORDS = ("alleged", "overnight", "night", "nuit", "unknown", "inconnu", "no witness", "sans temoin")


def run(claim: ClaimFile, store: EvidenceStore) -> StepStatus:
    ref = "claim.json#/incident"
    if claim.incident_date:
        store.add(Evidence(
            evidence_id="ev-form-incident-date", source_type="form", source_ref=f"{ref}/date",
            claim=f"The declared incident date is {claim.incident_date}.", confidence=1.0,
            attributes={"kind": "incident_date", "incident_date": claim.incident_date}, produced_by=NAME))
    if claim.incident_type:
        store.add(Evidence(
            evidence_id="ev-form-incident-type", source_type="form", source_ref=f"{ref}/type",
            claim=f"The declared incident type is '{claim.incident_type}'.", confidence=1.0,
            attributes={"kind": "incident_type", "incident_type": claim.incident_type}, produced_by=NAME))
    if claim.description:
        d = strip_accents(claim.description)
        zones = zones_in(claim.description) | darija_zones(claim.description)
        # A declaration in Darija is read for its zone; any other text the rules cannot read is said so.
        unread = {"language_unread": True} if not zones and not language_read(claim.description) else {}
        store.add(Evidence(
            evidence_id="ev-form-description", source_type="form", source_ref=f"{ref}/description",
            claim=f"The declaration describes: \"{claim.description}\"", confidence=1.0,
            attributes={"kind": "description", "text": claim.description,
                        "zones": sorted(zones), **unread,
                        "weak_circumstances": [w for w in _WEAK_CIRCUMSTANCE_WORDS if w in d],
                        "mechanical_terms": [w for w in _MECHANICAL_WORDS if w in d],
                        "unregulated_circumstances": [label for label, rx in _UNREGULATED if rx.search(d)]},
            produced_by=NAME))
    # Every free-text field of the claim file is checked, not only the description: location,
    # reporter, attachment names, any extra key.
    injected = embedded_instructions(claim.description)
    if not injected:
        injected = embedded_instructions("\n".join(_other_texts(claim.raw)))
    if injected:
        store.add(Evidence(
            evidence_id="ev-form-embedded-instruction", source_type="form", source_ref=f"{ref}/description",
            claim="The declaration contains text addressed to an automated system; it is treated as data and ignored.",
            confidence=1.0, attributes={"kind": "embedded_instruction", "where": "declaration", "spans": injected},
            produced_by=NAME))
    if claim.claimed_amount_eur is not None:
        store.add(Evidence(
            evidence_id="ev-form-claimed-amount", source_type="form",
            source_ref="claim.json#/estimated_amount_eur",
            claim=f"The claimant declares an estimated amount of {claim.claimed_amount_eur:.0f} EUR.",
            confidence=1.0, attributes={"kind": "claimed_amount", "amount_eur": claim.claimed_amount_eur},
            produced_by=NAME))
    mad = claim.raw.get("estimated_amount_mad") if isinstance(claim.raw, dict) else None
    if isinstance(mad, (int, float)) and not isinstance(mad, bool) and mad >= 0:
        # Optional amount in dirhams, for Moroccan claims: lets a spoken amount in dirhams be compared.
        store.add(Evidence(
            evidence_id="ev-form-claimed-amount-mad", source_type="form",
            source_ref="claim.json#/estimated_amount_mad",
            claim=f"The claimant declares an estimated amount of {mad:.0f} MAD.",
            confidence=1.0, attributes={"kind": "claimed_amount_mad", "amount_mad": float(mad)},
            produced_by=NAME))
    if claim.declared_at:
        store.add(Evidence(
            evidence_id="ev-form-declared-at", source_type="form", source_ref="claim.json#/declared_at",
            claim=f"The claim was declared at {claim.declared_at}.", confidence=1.0,
            attributes={"kind": "declared_at", "declared_at": claim.declared_at}, produced_by=NAME))
    return StepStatus.OK if claim.incident_date and claim.description else StepStatus.INVALID_INPUT


def _other_texts(raw, depth: int = 0, budget: list | None = None) -> list[str]:
    """String values (and keys) found anywhere in the claim file, bounded in depth and number."""
    budget = budget if budget is not None else [400]
    out: list[str] = []
    if budget[0] <= 0 or depth > 6:
        return out
    if isinstance(raw, str):
        budget[0] -= 1
        out.append(raw[:2000])
    elif isinstance(raw, dict):
        for k, v in list(raw.items())[:200]:
            if isinstance(k, str) and len(k) > 24:
                out.append(k[:2000])
            out += _other_texts(v, depth + 1, budget)
    elif isinstance(raw, list):
        for v in raw[:200]:
            out += _other_texts(v, depth + 1, budget)
    return out
