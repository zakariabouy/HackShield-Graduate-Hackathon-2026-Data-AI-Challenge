"""Downstream analysts that read ONLY the EvidenceStore: required-evidence check,
consistency auditor and fraud aggregator. Every finding cites evidence ids."""

from __future__ import annotations

from datetime import date, datetime

from .schemas import Consistency, ConsistencyIssue, EvidenceStore, FraudAssessment, FraudSignal
from .zones import compatible, describe

PHYSICAL_DAMAGE_TYPES = {"collision", "vandalism", "glass", "natural_event", "fire"}
FRAUD_HIGH = 0.60   # >= : fraud review
FRAUD_MEDIUM = 0.30  # >= : human review

# Signal weights (probability-like, combined with noisy-OR). Documented in docs/fraud-signals.md.
WEIGHTS = {
    "estimate_before_incident": 0.45,
    "incident_after_declaration": 0.45,
    "amount_inflated_major": 0.45,
    "amount_inflated_minor": 0.20,
    "no_visible_damage": 0.25,
    "zone_mismatch": 0.15,
    "recent_policy": 0.20,
    "late_declaration": 0.15,
    "weak_circumstances": 0.10,
    "high_amount": 0.10,
    "image_caption_conflict": 0.10,
    "statement_contradiction": 0.30,
}
# A transcript below this confidence can send a claim to a human, never to fraud review on its own
# (Whisper invents text in about 1% of transcripts).
AUDIO_CONFIDENT = 0.80


def _d(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date() if "T" in value else date.fromisoformat(value[:10])
    except ValueError:
        return None


class Facts:
    """Convenience view over the EvidenceStore (no access to raw files)."""

    def __init__(self, store: EvidenceStore):
        self.store = store
        one = lambda kind: (store.find(kind) or [None])[0]  # noqa: E731
        self.date_ev = one("incident_date")
        self.type_ev = one("incident_type")
        self.desc_ev = one("description")
        self.claimed_ev = one("claimed_amount")
        self.declared_ev = one("declared_at")
        self.coverage_ev = one("policy_coverage")
        self.deductible_ev = one("policy_deductible")
        self.period_ev = one("policy_period")
        self.incident_date = _d(self.date_ev.attributes["incident_date"]) if self.date_ev else None
        self.incident_type = self.type_ev.attributes["incident_type"] if self.type_ev else None
        self.claim_zones = set(self.desc_ev.attributes.get("zones", [])) if self.desc_ev else set()
        if self.incident_type == "mechanical_failure":
            self.claim_zones |= {"engine"}
        self.images = store.find("image_damage")
        self.damaged_images = [e for e in self.images if e.attributes.get("damage_detected")]
        self.bad_images = store.find("image_unreadable") + store.find("image_unanalysed") + store.find("image_inconclusive")
        self.bad_docs = store.find("document_unreadable")
        self.bad_audio = store.find("audio_unreadable") + store.find("audio_unanalysed")
        self.audio_date = one("audio_incident_date")
        self.audio_type = one("audio_incident_type")
        self.audio_zone = one("audio_zone")
        self.audio_amount = one("audio_amount")
        self.claimed_mad_ev = one("claimed_amount_mad")
        self.audio_weak = one("audio_circumstances")
        self.audio_unchecked = store.find("audio_unparsed")
        estimates = [e for e in store.find("document_amount")
                     if e.attributes.get("document_type") in ("repair_estimate", "invoice")]
        # A document is only relevant if it is about the declared damage (zone-compatible).
        self.relevant_estimates, self.irrelevant_estimates = [], []
        for e in estimates:
            zone_ev = self._doc_ev(e, "document_zone")
            zones = set(zone_ev.attributes.get("zones", [])) if zone_ev else set()
            (self.relevant_estimates if compatible(self.claim_zones, zones) else self.irrelevant_estimates).append(e)
        self.estimate = self.relevant_estimates[0] if self.relevant_estimates else None

    def _doc_ev(self, ev, kind):
        f = ev.attributes.get("file")
        return next((x for x in self.store.find(kind) if x.attributes.get("file") == f), None)

    def doc_date_ev(self, ev):
        return self._doc_ev(ev, "document_date")

    def doc_zone_ev(self, ev):
        return self._doc_ev(ev, "document_zone")

    @property
    def is_physical(self) -> bool:
        return self.incident_type in PHYSICAL_DAMAGE_TYPES


def required_evidence(store: EvidenceStore) -> list[str]:
    """Clause C-03: description + reasonable evidence of the damage."""
    f = Facts(store)
    missing = []
    if not f.desc_ev:
        missing.append("incident_description")
    if f.is_physical:
        if not f.images:
            missing.append("usable_damage_photo")
        elif not f.damaged_images:
            missing.append("photo_showing_declared_damage")
        if not f.estimate:
            missing.append("relevant_repair_estimate")
    return missing


def audit_consistency(store: EvidenceStore) -> Consistency:
    f = Facts(store)
    issues: list[ConsistencyIssue] = []

    if f.estimate and f.incident_date:
        dev = f.doc_date_ev(f.estimate)
        if dev and _d(dev.attributes["date"]) and _d(dev.attributes["date"]) < f.incident_date:
            issues.append(ConsistencyIssue(
                code="estimate_before_incident", severity="material",
                description=f"The repair estimate is dated {dev.attributes['date']}, before the declared incident ({f.incident_date}).",
                evidence_ids=[dev.evidence_id, f.date_ev.evidence_id]))
    if f.declared_ev and f.incident_date:
        dd = _d(f.declared_ev.attributes["declared_at"])
        if dd and dd < f.incident_date:
            issues.append(ConsistencyIssue(
                code="incident_after_declaration", severity="material",
                description=f"The claim was declared on {dd}, before the incident date {f.incident_date}.",
                evidence_ids=[f.declared_ev.evidence_id, f.date_ev.evidence_id]))
    if f.estimate and f.claimed_ev:
        est, claimed = f.estimate.attributes["amount_eur"], f.claimed_ev.attributes["amount_eur"]
        ratio = claimed / est if est else float("inf")
        if ratio > 1.2 or ratio < 0.5:
            issues.append(ConsistencyIssue(
                code="amount_mismatch", severity="material" if ratio > 1.5 or ratio < 0.5 else "minor",
                description=f"Declared amount {claimed:.0f} EUR vs repair estimate {est:.0f} EUR (ratio {ratio:.2f}).",
                evidence_ids=[f.claimed_ev.evidence_id, f.estimate.evidence_id]))
    desc = f.desc_ev.attributes if f.desc_ev else {}
    if f.incident_type != "mechanical_failure" and desc.get("mechanical_terms"):
        issues.append(ConsistencyIssue(
            code="mechanical_in_collision_claim", severity="minor",
            description=f"The declaration is filed as '{f.incident_type}' but describes a mechanical problem "
                        f"({', '.join(desc['mechanical_terms'])}). Mechanical failure without an insured collision is "
                        "excluded, so a handler must establish what caused the damage.",
            evidence_ids=[f.desc_ev.evidence_id, f.type_ev.evidence_id] if f.type_ev else [f.desc_ev.evidence_id]))
    if desc.get("unregulated_circumstances"):
        issues.append(ConsistencyIssue(
            code="unregulated_circumstance", severity="minor",
            description=f"The declaration mentions a circumstance the contract does not address "
                        f"({'; '.join(desc['unregulated_circumstances'])}). No clause allows the system to accept or "
                        "refuse on this basis.",
            evidence_ids=[f.desc_ev.evidence_id]))
    if f.is_physical and f.images and not f.damaged_images:
        issues.append(ConsistencyIssue(
            code="no_visible_damage", severity="minor",
            description="None of the submitted photos shows damage although physical damage is declared.",
            evidence_ids=[e.evidence_id for e in f.images] + ([f.desc_ev.evidence_id] if f.desc_ev else [])))
    if f.damaged_images and f.claim_zones:
        img_zones = set().union(*(set(e.attributes.get("zones", [])) for e in f.damaged_images))
        if not compatible(f.claim_zones, img_zones):
            issues.append(ConsistencyIssue(
                code="zone_mismatch_form_image", severity="minor",
                description=f"Declared zone {sorted(f.claim_zones)} differs from damaged zone in photos {sorted(img_zones)}.",
                evidence_ids=[f.desc_ev.evidence_id] + [e.evidence_id for e in f.damaged_images]))
    if f.estimate and f.damaged_images:
        zev = f.doc_zone_ev(f.estimate)
        img_zones = set().union(*(set(e.attributes.get("zones", [])) for e in f.damaged_images))
        if zev and not compatible(set(zev.attributes.get("zones", [])), img_zones):
            issues.append(ConsistencyIssue(
                code="zone_mismatch_estimate_image", severity="minor",
                description=f"Estimate zone '{zev.attributes['text']}' differs from damaged zone in photos {sorted(img_zones)}.",
                evidence_ids=[zev.evidence_id] + [e.evidence_id for e in f.damaged_images]))
    for e in f.irrelevant_estimates:
        zev = f.doc_zone_ev(e)
        issues.append(ConsistencyIssue(
            code="document_scope_mismatch", severity="minor",
            description=f"Document {e.attributes['file']} concerns '{zev.attributes['text'] if zev else '?'}', "
                        f"not the declared {f.incident_type or 'incident'}; it is not used as evidence of this damage.",
            evidence_ids=[e.evidence_id] + ([zev.evidence_id] if zev else [])))
    amounts = sorted({round(e.attributes["amount_eur"], 2) for e in f.relevant_estimates})
    if len(amounts) > 1 and amounts[-1] > amounts[0] * 1.05:
        # Two estimates for the same damage with different totals: choosing one would be a guess.
        issues.append(ConsistencyIssue(
            code="conflicting_estimates", severity="minor",
            description=f"{len(f.relevant_estimates)} repair estimates give different totals "
                        f"({', '.join(f'{a:.0f} EUR' for a in amounts)}); a handler must say which one applies.",
            evidence_ids=[e.evidence_id for e in f.relevant_estimates]))
    if f.desc_ev and f.desc_ev.attributes.get("language_unread"):
        # The declaration could not be read (language the rules do not cover): it may contradict
        # the photos or the estimate, so nothing is decided automatically on it.
        issues.append(ConsistencyIssue(
            code="description_not_understood", severity="minor",
            description="The declaration is written in a language or wording the system does not read, so it was not "
                        "checked against the photos and the estimate.",
            evidence_ids=[f.desc_ev.evidence_id]))
    issues += _audit_statement(f)
    for e in f.bad_images + f.bad_docs + f.bad_audio:
        issues.append(ConsistencyIssue(code="unusable_attachment", severity="minor", description=e.claim,
                                       evidence_ids=[e.evidence_id]))
    for e in f.images:
        if not e.attributes.get("visual_text_agree", True):
            issues.append(ConsistencyIssue(code="image_caption_conflict", severity="minor",
                                           description=e.claim, evidence_ids=[e.evidence_id]))

    missing = required_evidence(store)
    if any(i.severity == "material" for i in issues):
        status = "inconsistent"
    elif issues or missing:
        status = "ambiguous"
    else:
        status = "consistent"
    return Consistency(status=status, issues=issues)


def _audit_statement(f: Facts) -> list[ConsistencyIssue]:
    """Recorded statement (audio agent) against the written declaration. The recording can only
    add contradictions for a human to check; it never confirms coverage on its own."""
    issues: list[ConsistencyIssue] = []

    def severity(ev) -> str:
        # C-04: a contradiction on the date or the nature of the event is material, but only if
        # the transcript is reliable enough to support it.
        return "material" if ev.confidence >= AUDIO_CONFIDENT else "minor"

    if f.audio_date and f.incident_date:
        a = f.audio_date.attributes
        same_day = a["day"] == f.incident_date.day and a["month"] == f.incident_date.month
        same = same_day and (a["year"] is None or a["year"] == f.incident_date.year)
        if not same:
            said = a["date"] or f"{a['day']:02d}/{a['month']:02d}"
            # Only the year differs in a Darija statement: the Darija speech model mishears years
            # ("2006" for "ألفين وستة وعشرين" on AUD-011), so a handler checks it; it is no fraud signal.
            year_only = same_day and a.get("language") == "ary"
            issues.append(ConsistencyIssue(
                code="audio_date_mismatch", severity="minor" if year_only else severity(f.audio_date),
                description=f"In the recorded statement the incident date is {said}, but the declaration says {f.incident_date}.",
                evidence_ids=[f.audio_date.evidence_id, f.date_ev.evidence_id]))
    if f.audio_type and f.incident_type and f.audio_type.attributes["incident_type"] != f.incident_type:
        issues.append(ConsistencyIssue(
            code="audio_type_mismatch", severity=severity(f.audio_type),
            description=f"The recorded statement describes a {f.audio_type.attributes['incident_type'].replace('_', ' ')}, "
                        f"but the declaration says {f.incident_type.replace('_', ' ')}.",
            evidence_ids=[f.audio_type.evidence_id, f.type_ev.evidence_id]))
    form_zone_issue = False
    if f.audio_zone and f.claim_zones:
        zones = set(f.audio_zone.attributes.get("zones", []))
        if not compatible(f.claim_zones, zones):
            form_zone_issue = True
            issues.append(ConsistencyIssue(
                code="zone_mismatch_form_audio", severity="minor",
                description=f"Declared zone {sorted(f.claim_zones)} differs from the zone in the recorded statement {sorted(zones)}.",
                evidence_ids=[f.desc_ev.evidence_id, f.audio_zone.evidence_id]))
    if f.audio_zone and not form_zone_issue:
        # A vague declaration ("lateral impact") accepts any side said aloud, so the spoken zone is
        # also compared with what the estimate and the photos show.
        zones = set(f.audio_zone.attributes.get("zones", []))
        zev = f.doc_zone_ev(f.estimate) if f.estimate else None
        against = [(set(zev.attributes.get("zones", [])), "the repair estimate", [zev.evidence_id])] if zev else []
        if f.damaged_images:
            against.append((set().union(*(set(e.attributes.get("zones", [])) for e in f.damaged_images)), "the photos",
                            [e.evidence_id for e in f.damaged_images]))
        clash = [(z, name, ids) for z, name, ids in against if not compatible(z, zones)]
        if clash:
            issues.append(ConsistencyIssue(
                code="zone_mismatch_statement_evidence", severity="minor",
                description=f"The recorded statement places the damage on {describe(zones)}, but "
                            + " and ".join(f"{name} {'show' if name.endswith('s') else 'shows'} {describe(z)}"
                                           for z, name, _ in clash) + ".",
                evidence_ids=[f.audio_zone.evidence_id] + [i for _, _, ids in clash for i in ids]))
    for e in f.audio_unchecked:
        # The claimant said something the system could not check (e.g. a statement in Darija).
        # It may contradict the declaration, so it blocks an automatic decision: a handler listens.
        issues.append(ConsistencyIssue(code="audio_not_checked", severity="minor", description=e.claim,
                                       evidence_ids=[e.evidence_id]))
    # Amounts are compared in the same currency only: a spoken amount in dirhams against a declared
    # amount in euros would need an exchange rate, which is a guess. It stays as evidence for the handler.
    said_amounts = f.audio_amount.attributes if f.audio_amount else {}
    for currency, written_ev in (("eur", f.claimed_ev), ("mad", f.claimed_mad_ev)):
        said = said_amounts.get(f"amount_{currency}")
        written = written_ev.attributes.get(f"amount_{currency}") if written_ev else None
        if said is not None and written and not 0.8 <= said / written <= 1.25:
            issues.append(ConsistencyIssue(
                code="audio_amount_mismatch", severity="minor",
                description=f"The recorded statement mentions {said:.0f} {currency.upper()}, but the declared amount "
                            f"is {written:.0f} {currency.upper()}.",
                evidence_ids=[f.audio_amount.evidence_id, written_ev.evidence_id]))
    return issues


def score_fraud(store: EvidenceStore) -> FraudAssessment:
    """Explainable noisy-OR: score = 1 - prod(1 - w_i). A signal is never proof of fraud (C-04)."""
    f = Facts(store)
    signals: list[FraudSignal] = []
    issues = store.consistency.issues if store.consistency else []
    for i in issues:
        if i.code in ("estimate_before_incident", "incident_after_declaration"):
            signals.append(FraudSignal(code=i.code, description=i.description, weight=WEIGHTS[i.code], evidence_ids=i.evidence_ids))
        elif i.code == "amount_mismatch" and "ratio" in i.description:
            major = i.severity == "material"
            signals.append(FraudSignal(code="amount_inflated_major" if major else "amount_inflated_minor",
                                       description=i.description,
                                       weight=WEIGHTS["amount_inflated_major" if major else "amount_inflated_minor"],
                                       evidence_ids=i.evidence_ids))
        elif i.code == "no_visible_damage":
            signals.append(FraudSignal(code=i.code, description=i.description, weight=WEIGHTS[i.code], evidence_ids=i.evidence_ids))
        elif i.code.startswith("zone_mismatch"):
            signals.append(FraudSignal(code="zone_mismatch", description=i.description, weight=WEIGHTS["zone_mismatch"], evidence_ids=i.evidence_ids))
        elif i.code in ("audio_date_mismatch", "audio_type_mismatch") and i.severity == "material":
            signals.append(FraudSignal(code="statement_contradiction", description=i.description,
                                       weight=WEIGHTS["statement_contradiction"], evidence_ids=i.evidence_ids))
        elif i.code == "image_caption_conflict":
            signals.append(FraudSignal(code=i.code, description=i.description, weight=WEIGHTS[i.code], evidence_ids=i.evidence_ids))

    if f.period_ev and f.period_ev.attributes.get("tenure_days") is not None and 0 <= f.period_ev.attributes["tenure_days"] < 30:
        signals.append(FraudSignal(code="recent_policy", weight=WEIGHTS["recent_policy"],
                                   description=f"Incident only {f.period_ev.attributes['tenure_days']} days after policy start.",
                                   evidence_ids=[f.period_ev.evidence_id, f.date_ev.evidence_id]))
    if f.declared_ev and f.incident_date:
        dd = _d(f.declared_ev.attributes["declared_at"])
        if dd and (dd - f.incident_date).days > 30:
            signals.append(FraudSignal(code="late_declaration", weight=WEIGHTS["late_declaration"],
                                       description=f"Declared {(dd - f.incident_date).days} days after the incident.",
                                       evidence_ids=[f.declared_ev.evidence_id, f.date_ev.evidence_id]))
    weak_form = f.desc_ev.attributes.get("weak_circumstances") if f.desc_ev else None
    weak_audio = f.audio_weak.attributes.get("weak_circumstances") if f.audio_weak else None
    if weak_form or weak_audio:
        # One signal, whatever the number of sources: the same circumstances are not counted twice.
        parts = ([f"in the declaration: {', '.join(weak_form)}"] if weak_form else []) + \
                ([f"in the recorded statement: {', '.join(weak_audio)}"] if weak_audio else [])
        signals.append(FraudSignal(code="weak_circumstances", weight=WEIGHTS["weak_circumstances"],
                                   description=f"Unverifiable circumstances {'; '.join(parts)}.",
                                   evidence_ids=([f.desc_ev.evidence_id] if weak_form else [])
                                   + ([f.audio_weak.evidence_id] if weak_audio else [])))
    if f.claimed_ev and f.claimed_ev.attributes["amount_eur"] > 8000:
        signals.append(FraudSignal(code="high_amount", weight=WEIGHTS["high_amount"],
                                   description=f"High declared amount ({f.claimed_ev.attributes['amount_eur']:.0f} EUR).",
                                   evidence_ids=[f.claimed_ev.evidence_id]))

    p_clean = 1.0
    for s in signals:
        p_clean *= 1 - s.weight
    score = round(1 - p_clean, 4)
    missing = required_evidence(store)
    if score >= FRAUD_HIGH:
        level = "high"
    elif missing:
        level = "unknown"  # C-03: missing evidence does not prove fraud, and blocks a reliable score
    elif score >= FRAUD_MEDIUM:
        level = "medium"
    else:
        level = "low"
    return FraudAssessment(score=score, level=level, signals=signals)
