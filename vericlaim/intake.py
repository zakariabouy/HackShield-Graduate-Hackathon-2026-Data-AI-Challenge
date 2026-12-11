"""Intake: load a claim file, normalise its format and validate it.

Two input formats are accepted:
* synthetic-dataset style (``data/synthetic-dataset/claims.json`` entries, policy looked up
  in ``policies.json``);
* sample-claim style (``data/sample-claim/claim.json``, policy embedded).

Validation never raises on business problems: it returns a list of issues so that the
orchestrator can keep going and route the claim to a human with an explicit status.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

IMAGE_EXT = {".svg", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DOCUMENT_EXT = {".pdf", ".txt", ".md"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg"}
# Limits on what a claim file may carry. Anything above is not read and a handler is told.
MAX_ATTACHMENTS = 40
MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024       # photos, PDFs, recordings
MAX_TEXT_BYTES = 2 * 1024 * 1024              # .txt / .md / .svg
MAX_DESCRIPTION_CHARS = 250_000
MAX_CLAIM_ID_CHARS = 80
TEXT_EXT = {".txt", ".md", ".svg"}
# Attachments must sit in the claim folder or in the repository's data folder (the official
# cases reference ``../sample-claim/``). Anything else is refused, never opened.
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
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
        slug = "".join(c if c.isascii() and c.isalnum() else "-" for c in stem).strip("-")
        if all(c.isascii() for c in stem):
            return slug or "file"
        # Evidence ids are ASCII: a name in Arabic (or with emoji) keeps a short stable hash instead.
        return f"{slug or 'file'}-{hashlib.sha1(stem.encode('utf-8', 'replace')).hexdigest()[:8]}"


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
    except (TypeError, ValueError, OverflowError):
        return None


def load_policies(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {p["policy_id"]: p for p in data}


def _inside(path: Path, roots: list[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def safe_name(value: Any, limit: int = MAX_CLAIM_ID_CHARS) -> str:
    """A claim id reduced to characters that are safe in a file name and in a log line."""
    text = "".join(c if (c.isalnum() and c.isascii()) or c in "-_." else "-" for c in str(value))
    return text.strip(".-")[:limit] or "UNKNOWN"


def normalise(raw: dict[str, Any], base_dir: Path, policies: dict[str, dict[str, Any]] | None = None,
              attachment_roots: list[Path] | None = None) -> ClaimFile:
    """Turn either input format into a ``ClaimFile`` and collect validation issues."""
    issues: list[dict[str, str]] = []
    base_dir = Path(base_dir)
    if attachment_roots is None:
        # An operator can allow more folders (e.g. a shared recordings folder); a claim file cannot.
        extra = [r for r in os.environ.get("VERICLAIM_ATTACHMENT_ROOTS", "").split(os.pathsep) if r.strip()]
        attachment_roots = [base_dir, DATA_ROOT, *extra]
    roots = [Path(r).resolve() for r in attachment_roots]
    if not isinstance(raw, dict):
        issues.append({"code": "invalid_claim_file", "severity": "blocking",
                       "detail": f"the claim file is a {type(raw).__name__}, not an object"})
        raw = {}
    incident = raw.get("incident") or {}
    if not isinstance(incident, dict):
        issues.append({"code": "invalid_incident", "severity": "blocking",
                       "detail": "the incident block is not an object"})
        incident = {}

    claim_id = raw.get("claim_id")
    claim_id = claim_id.strip() if isinstance(claim_id, str) else ("" if claim_id is None or isinstance(claim_id, (dict, list, bool)) else str(claim_id))
    if not claim_id:
        issues.append({"code": "missing_claim_id", "severity": "blocking", "detail": "claim_id is missing"})
        claim_id = "UNKNOWN"
    elif safe_name(claim_id) != claim_id:
        # Path separators, control characters or an over-long id: it ends up in file names and logs.
        issues.append({"code": "invalid_claim_id", "severity": "blocking",
                       "detail": f"claim_id '{safe_name(claim_id)}' contained characters that are not allowed or was too long"})
        claim_id = safe_name(claim_id)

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
    if incident_type is not None and not isinstance(incident_type, str):
        incident_type = str(incident_type)[:60]
    description = incident.get("description")
    if description is not None and not isinstance(description, str):
        issues.append({"code": "invalid_description", "severity": "blocking",
                       "detail": "the incident description is not text"})
        description = ""
    description = (description or "").strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        issues.append({"code": "description_too_long", "severity": "blocking",
                       "detail": f"the incident description has {len(description)} characters (limit {MAX_DESCRIPTION_CHARS}); "
                                 "only the beginning was read"})
        description = description[:MAX_DESCRIPTION_CHARS]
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
        if isinstance(amount, (bool, dict, list)):
            raise TypeError
        amount = float(amount) if amount is not None else None
        if amount is not None and (amount < 0 or amount != amount or amount in (float("inf"), float("-inf"))):
            issues.append({"code": "negative_amount", "severity": "blocking",
                           "detail": "claimed amount is negative or not a finite number"})
            amount = None
    except (TypeError, ValueError, OverflowError):
        issues.append({"code": "invalid_amount", "severity": "blocking",
                       "detail": f"claimed amount '{str(amount)[:60]}' is not a number"})
        amount = None

    attachments: list[Attachment] = []
    listed = raw.get("attachments") or []
    if not isinstance(listed, list):
        issues.append({"code": "invalid_attachments", "severity": "blocking",
                       "detail": "attachments is not a list"})
        listed = []
    if len(listed) > MAX_ATTACHMENTS:
        issues.append({"code": "too_many_attachments", "severity": "blocking",
                       "detail": f"{len(listed)} attachments listed (limit {MAX_ATTACHMENTS}); the rest was not read"})
        listed = listed[:MAX_ATTACHMENTS]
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
        shown = safe_name(Path(rel.replace("\\", "/")).name, 60)
        try:
            if "\x00" in rel or any(ord(ch) < 32 for ch in rel):
                raise ValueError("control character in path")
            if any(len(part) > 255 for part in Path(rel.replace("\\", "/")).parts):
                # no file system stores such a name; Windows reports it as merely missing, so say it here
                raise ValueError("file name too long")
            path = (base_dir / rel).resolve()
            inside = _inside(path, roots)
            exists = inside and path.is_file()
            size = path.stat().st_size if exists else 0
        except (ValueError, OSError, RuntimeError) as exc:
            issues.append({"code": "invalid_attachment_path", "severity": "blocking",
                           "detail": f"attachment path '{shown}' cannot be used ({type(exc).__name__})"})
            continue
        if not inside:
            # Path traversal or an absolute path: the file is never opened and a handler is told.
            issues.append({"code": "attachment_outside_claim_folder", "severity": "blocking",
                           "detail": f"attachment '{shown}' points outside the claim folder and was not opened"})
            continue
        att = Attachment(path=path, kind=_kind_for(path, declared), declared_type=declared)
        if not exists:
            issues.append({"code": "attachment_missing", "severity": "warning", "detail": f"attachment {rel[:200]} not found"})
        elif att.kind == "unsupported":
            issues.append({"code": "unsupported_file_type", "severity": "warning", "detail": f"{rel[:200]} has an unsupported type"})
        elif size > (MAX_TEXT_BYTES if path.suffix.lower() in TEXT_EXT else MAX_ATTACHMENT_BYTES):
            issues.append({"code": "attachment_too_large", "severity": "blocking",
                           "detail": f"attachment '{shown}' is {size / 1e6:.1f} MB, above the size limit, and was not read"})
            att.kind = "unsupported"
        attachments.append(att)
    seen: dict[str, str] = {}
    for att in attachments:
        if att.kind == "unsupported" or not att.exists:
            continue
        try:
            digest = hashlib.sha1(att.path.read_bytes()).hexdigest()
        except OSError:
            continue
        if digest in seen and seen[digest] != att.path.name:
            issues.append({"code": "duplicate_attachment", "severity": "warning",
                           "detail": f"{att.path.name} is the same file as {seen[digest]}; it adds no evidence"})
        seen.setdefault(digest, att.path.name)
    if not attachments:
        issues.append({"code": "no_attachments", "severity": "warning", "detail": "the claim has no attachments"})

    return ClaimFile(
        claim_id=claim_id,
        raw=raw,
        incident_date=incident_date,
        incident_type=incident_type,
        description=description,
        location=incident.get("location") if isinstance(incident.get("location"), str) else None,
        claimed_amount_eur=amount,
        declared_at=raw.get("declared_at") if isinstance(raw.get("declared_at"), str) else None,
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
    except (TypeError, ValueError, OverflowError):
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
