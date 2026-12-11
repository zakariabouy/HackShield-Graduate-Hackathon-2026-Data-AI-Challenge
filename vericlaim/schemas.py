"""Typed contracts shared by every stage of the pipeline.

The EvidenceStore models mirror ``contracts/evidence-store.schema.json`` from the
starter kit; ``EvidenceStore.to_contract()`` emits exactly that contract so it can
be validated with jsonschema. Everything the arbiter is allowed to see lives here.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVIDENCE_ID_PATTERN = r"^ev-[a-z0-9-]+$"


class StepStatus(str, Enum):
    """Error states required by ARCHITECTURE.md, plus ``ok`` and ``skipped``."""

    OK = "ok"
    SKIPPED = "skipped"
    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


SourceType = Literal["form", "image", "pdf", "audio", "contract"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(pattern=EVIDENCE_ID_PATTERN)
    source_type: SourceType
    source_ref: str
    claim: str
    confidence: float = Field(ge=0.0, le=1.0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    produced_by: str = "unknown"


class FraudSignal(BaseModel):
    code: str
    description: str
    weight: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)


class FraudAssessment(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    level: Literal["low", "medium", "high", "unknown"]
    signals: list[FraudSignal] = Field(default_factory=list)
    method: str = "noisy-or over weighted rule signals"


class ConsistencyIssue(BaseModel):
    code: str
    severity: Literal["minor", "material"]
    description: str
    evidence_ids: list[str] = Field(default_factory=list)


class Consistency(BaseModel):
    status: Literal["consistent", "ambiguous", "inconsistent"]
    issues: list[ConsistencyIssue] = Field(default_factory=list)


class ClauseHit(BaseModel):
    clause_id: str
    title: str
    text: str
    score: float
    query: str


class EvidenceStore(BaseModel):
    """The only object the arbiter is allowed to read."""

    claim_id: str
    domain: Literal["auto"] = "auto"
    evidences: list[Evidence] = Field(default_factory=list)
    fraud: FraudAssessment | None = None
    consistency: Consistency | None = None
    clauses: list[ClauseHit] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    agent_status: dict[str, StepStatus] = Field(default_factory=dict)

    def add(self, evidence: Evidence) -> None:
        if self.get(evidence.evidence_id) is not None:
            raise ValueError(f"duplicate evidence_id {evidence.evidence_id}")
        self.evidences.append(evidence)

    def get(self, evidence_id: str) -> Evidence | None:
        return next((e for e in self.evidences if e.evidence_id == evidence_id), None)

    def ids(self) -> set[str]:
        return {e.evidence_id for e in self.evidences}

    def by_source(self, source_type: str) -> list[Evidence]:
        return [e for e in self.evidences if e.source_type == source_type]

    def find(self, kind: str) -> list[Evidence]:
        """Evidences whose ``attributes.kind`` equals ``kind``."""
        return [e for e in self.evidences if e.attributes.get("kind") == kind]

    def to_contract(self) -> dict[str, Any]:
        """Serialise to the starter-kit JSON contract (extra fields kept in attributes)."""
        return {
            "claim_id": self.claim_id,
            "domain": self.domain,
            "evidences": [
                {
                    "evidence_id": e.evidence_id,
                    "source_type": e.source_type,
                    "source_ref": e.source_ref,
                    "claim": e.claim,
                    "confidence": round(e.confidence, 4),
                    "attributes": {**e.attributes, "produced_by": e.produced_by},
                }
                for e in self.evidences
            ],
            "fraud": {
                "score": round(self.fraud.score, 4) if self.fraud else 0.0,
                "signals": [s.description for s in self.fraud.signals] if self.fraud else [],
            },
            "consistency": {
                "status": self.consistency.status if self.consistency else "ambiguous",
                "issues": [i.description for i in self.consistency.issues] if self.consistency else [],
            },
        }


Decision = Literal["covered", "not_covered", "undetermined"]
Route = Literal["automatic", "human_review", "fraud_review"]


class DecisionRecord(BaseModel):
    """Final output. Mirrors RESULTS_EXPECTATIONS.md, with extra audit fields."""

    claim_id: str
    decision: Decision
    route: Route
    fraud_score: float
    fraud_risk: Literal["low", "medium", "high", "unknown"]
    fraud_signals: list[str]
    eligible_amount_eur: float | None
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool
    explanation: str
    reasons: list[dict[str, Any]] = Field(default_factory=list)
    status: StepStatus = StepStatus.OK

    @field_validator("citations")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("a decision must cite at least one evidence or clause")
        return v
