"""Intake: load a claim file, normalise its format and validate it.

Two input formats are accepted:
* synthetic-dataset style (``data/synthetic-dataset/claims.json`` entries, policy looked up
  in ``policies.json``);
* sample-claim style (``data/sample-claim/claim.json``, policy embedded).

Validation never raises on business problems: it returns a list of issues so that the
orchestrator can keep going and route the claim to a human with an explicit status.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

IMAGE_EXT = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DOCUMENT_EXT = {".pdf", ".txt", ".md"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg"}
KNOWN_INCIDENT_TYPES = {"collision", "mechanical_failure", "theft", "glass", "vandalism", "fire", "natural_event"}


@dataclass
class Attachment:
    path: Path
    kind: str  # image | document | audio | unsupported
    declared_type: str | None = None

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def slug(self) -> str:
        stem = self.path.stem.lower()
        return "".join(c if c.isalnum() else "-" for c in stem).strip("-") or "file"


@dataclass
class ClaimFile:
    claim_id: str
    raw: dict[str, Any]
    incident_date: str | None
    incident_type: str | None
    description: str
    location: str | None
    claimed_amount_eur: float | None
    declared_at: str | None
    policy: dict[str, Any] | None
    attachments: list[Attachment]
    base_dir: Path
    issues: list[dict[str, str]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not any(i["severity"] == "blocking" for i in self.issues)


def _kind_for(path: Path, declared: str | None) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in DOCUMENT_EXT:
        return "document"
    if ext in AUDIO_EXT:
        return "audio"
    return "unsupported"


def _parse_date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def load_policies(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {p["policy_id"]: p for p in data}


def normalise(raw: dict[str, Any], base_dir: Path, policies: dict[str, dict[str, Any]] | None = None) -> ClaimFile:
    """Turn either input format into a ``ClaimFile`` and collect validation issues."""
    issues: list[dict[str, str]] = []
    base_dir = Path(base_dir)
    incident = raw.get("incident") or {}
    if not isinstance(incident, dict):
        issues.append({"code": "invalid_incident", "severity": "blocking",
                       "detail": "the incident block is not an object"})
        incident = {}

    claim_id = str(raw.get("claim_id") or "").strip()
    if not claim_id:
        issues.append({"code": "missing_claim_id", "severity": "blocking", "detail": "claim_id is missing"})
        claim_id = "UNKNOWN"

    # Policy: embedded (sample-claim) or referenced (synthetic-dataset).
    policy = None
    if isinstance(raw.get("policy"), dict):
        policy = dict(raw["policy"])
        cov = policy.get("coverage")
        if isinstance(cov, str):
            policy["coverage"] = [_coverage_alias(cov)]
    elif raw.get("policy_id"):
        pid = raw["policy_id"]
        policy = (policies or {}).get(pid) if isinstance(pid, str) else None
        if policy is None:
            issues.append({"code": "policy_not_found", "severity": "blocking",
                           "detail": f"policy {pid} is not in the policy register"})
    else:
        issues.append({"code": "missing_policy", "severity": "blocking", "detail": "no policy reference"})
    if policy is not None:
        issues.extend(_policy_issues(policy, from_register=not isinstance(raw.get("policy"), dict)))

    incident_date = incident.get("date")
    if not incident_date:
        issues.append({"code": "missing_incident_date", "severity": "blocking", "detail": "incident date is missing"})
    elif not isinstance(incident_date, str) or _parse_date(incident_date) is None:
        issues.append({"code": "invalid_incident_date", "severity": "blocking",
                       "detail": f"incident date '{incident_date}' is not ISO-8601"})
        incident_date = None

    incident_type = incident.get("type")
    description = str(incident.get("description") or "").strip()
    if not incident_type:
        incident_type = _infer_type(description)
        issues.append({"code": "missing_incident_type", "severity": "warning",
                       "detail": f"incident type missing, inferred '{incident_type}' from the description"})
    elif incident_type not in KNOWN_INCIDENT_TYPES:
        issues.append({"code": "unknown_incident_type", "severity": "warning",
                       "detail": f"incident type '{incident_type}' is not recognised"})
    if not description:
        issues.append({"code": "missing_description", "severity": "warning",
                       "detail": "incident description is missing (clause C-03 requires one)"})

    amount = raw.get("estimated_amount_eur", incident.get("estimated_amount_eur"))
    try:
        amount = float(amount) if amount is not None else None
        if amount is not None and (amount < 0 or amount != amount or amount in (float("inf"), float("-inf"))):
            issues.append({"code": "negative_amount", "severity": "blocking",
                           "detail": "claimed amount is negative or not a finite number"})
            amount = None
    except (TypeError, ValueError):
        issues.append({"code": "invalid_amount", "severity": "blocking",
                       "detail": f"claimed amount '{str(amount)[:60]}' is not a number"})
        amount = None

    attachments: list[Attachment] = []
    listed = raw.get("attachments") or []
    if not isinstance(listed, list):
        issues.append({"code": "invalid_attachments", "severity": "blocking",
                       "detail": "attachments is not a list"})
        listed = []
    for item in listed:
        declared = None
        if isinstance(item, dict):
            declared, rel = item.get("type"), str(item.get("path") or "")
        elif isinstance(item, str):
            rel = item
        else:
            issues.append({"code": "invalid_attachment_entry", "severity": "warning",
                           "detail": f"attachment entry {str(item)[:40]!r} is not a path"})
            continue
        if not rel.strip():
            issues.append({"code": "invalid_attachment_entry", "severity": "warning", "detail": "empty attachment path"})
            continue
        path = (base_dir / rel).resolve()
        att = Attachment(path=path, kind=_kind_for(path, declared), declared_type=declared)
        if not att.exists:
            issues.append({"code": "attachment_missing", "severity": "warning", "detail": f"attachment {rel} not found"})
        elif att.kind == "unsupported":
            issues.append({"code": "unsupported_file_type", "severity": "warning", "detail": f"{rel} has an unsupported type"})
        attachments.append(att)
    if not attachments:
        issues.append({"code": "no_attachments", "severity": "warning", "detail": "the claim has no attachments"})

    return ClaimFile(
        claim_id=claim_id,
        raw=raw,
        incident_date=incident_date,
        incident_type=incident_type,
        description=description,
        location=incident.get("location"),
        claimed_amount_eur=amount,
        declared_at=raw.get("declared_at"),
        policy=policy,
        attachments=attachments,
        base_dir=base_dir,
        issues=issues,
    )


def _policy_issues(policy: dict[str, Any], from_register: bool) -> list[dict[str, str]]:
    """A policy that cannot be checked (period, cover, deductible) blocks any automatic decision.

    The embedded demo format (``data/sample-claim``) carries no effective dates; this is
    accepted there, the period is then reported as not checkable.
    """
    out = []

    def block(code, detail):
        out.append({"code": code, "severity": "blocking", "detail": detail})

    cov = policy.get("coverage")
    if not isinstance(cov, list) or not cov or not all(isinstance(c, str) for c in cov):
        block("invalid_policy_coverage", "the policy has no usable coverage list")
    for key in ("effective_from", "effective_to"):
        value = policy.get(key)
        if value is None:
            if from_register:
                block("missing_policy_period", f"the policy has no {key} date")
        elif not isinstance(value, str) or _parse_date(value) is None:
            block("invalid_policy_period", f"policy {key} '{str(value)[:30]}' is not a date")
    ded = policy.get("deductible_eur")
    try:
        if ded is None or isinstance(ded, bool) or float(ded) < 0:
            raise ValueError
    except (TypeError, ValueError):
        block("invalid_policy_deductible", "the policy deductible is missing or not a non-negative number")
    return out


def _coverage_alias(label: str) -> str:
    label = label.lower()
    if "collision" in label:
        return "collision_damage"
    if "vol" in label or "theft" in label:
        return "theft"
    if "bris" in label or "glass" in label:
        return "glass"
    if "tiers" in label or "liability" in label:
        return "third_party_liability"
    return label.replace(" ", "_")


def _infer_type(description: str) -> str:
    d = description.lower()
    if any(w in d for w in ("engine", "moteur", "panne", "mechanical", "breakdown", "gearbox")):
        return "mechanical_failure"
    if any(w in d for w in ("stolen", "theft", "vol ")):
        return "theft"
    if any(w in d for w in ("windshield", "pare-brise", "glass")):
        return "glass"
    if any(w in d for w in ("impact", "collision", "choc", "crash", "hit")):
        return "collision"
    return "unknown"
