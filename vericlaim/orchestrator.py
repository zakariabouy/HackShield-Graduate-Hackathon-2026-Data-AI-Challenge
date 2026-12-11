"""Deterministic coordinator. A fixed graph, no LLM in control flow.

intake -> [form | policy | document | image | audio] (parallel) -> contract RAG
       -> consistency audit -> fraud score -> blind arbiter -> citation check
       -> (optional LLM explanation, validated) -> letter

Every step is timed and gets an explicit status; an exception in one specialist becomes
``extraction_failed`` for that step and the graph still runs to the end.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import jsonschema

from . import analysis, arbiter, citations, letter, llm
from .agents import audio_agent, document_agent, form_agent, image_agent, policy_agent
from .contract_rag import TOPIC_QUERIES, ContractIndex
from .intake import ClaimFile, load_policies, normalise
from .schemas import Evidence, DecisionRecord, EvidenceStore, StepStatus

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONTRACT = ROOT / "data/synthetic-dataset/contracts/auto-policy-synthetic.md"
DEFAULT_POLICIES = ROOT / "data/synthetic-dataset/policies.json"
SCHEMA = json.loads((ROOT / "contracts/evidence-store.schema.json").read_text(encoding="utf-8"))

SPECIALISTS: dict[str, Callable[[ClaimFile, EvidenceStore], StepStatus]] = {
    "form_agent": form_agent.run,
    "policy_agent": policy_agent.run,
    "document_agent": document_agent.run,
    "image_agent": image_agent.run,
    "audio_agent": audio_agent.run,
}


class Trace:
    def __init__(self):
        self.steps: list[dict[str, Any]] = []

    def run(self, name: str, fn: Callable[[], Any], ok_status=StepStatus.OK):
        t0 = time.perf_counter()
        try:
            out = fn()
            status = out if isinstance(out, StepStatus) else ok_status
            err = None
        except Exception as exc:  # the graph always finishes
            out, status, err = None, StepStatus.EXTRACTION_FAILED, f"{type(exc).__name__}: {exc}"[:300]
        self.steps.append({"step": name, "status": status.value, "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                           **({"error": err} if err else {})})
        return out, status


def process_claim(raw: dict[str, Any], base_dir: Path, policies: dict | None = None,
                  contract_path: Path = DEFAULT_CONTRACT, use_llm: bool = True) -> dict[str, Any]:
    t_start = time.perf_counter()
    trace = Trace()
    policies = policies if policies is not None else load_policies(DEFAULT_POLICIES)
    index = ContractIndex.from_file(str(contract_path))
    contract_ids = set(index.by_id)

    claim, _ = trace.run("intake_validation", lambda: normalise(raw, base_dir, policies))
    store = EvidenceStore(claim_id=claim.claim_id if claim else str(raw.get("claim_id", "UNKNOWN")))
    trace.steps[-1]["issues"] = claim.issues if claim else []
    if claim and not claim.is_valid:
        trace.steps[-1]["status"] = StepStatus.INVALID_INPUT.value
        # The arbiter is blind to the raw claim, so blocking intake problems reach it as evidence.
        blocking = [i for i in claim.issues if i["severity"] == "blocking"]
        store.add(Evidence(
            evidence_id="ev-intake-blocking-issues", source_type="form", source_ref="claim.json",
            claim="The claim file failed validation: " + "; ".join(i["detail"] for i in blocking) + ".",
            confidence=1.0, produced_by="intake_validation",
            attributes={"kind": "intake_blocking", "codes": [i["code"] for i in blocking]}))

    if claim:
        # Specialists write into private stores in parallel, merged afterwards (no shared mutation).
        def run_specialist(name):
            local = EvidenceStore(claim_id=store.claim_id)
            t0 = time.perf_counter()
            try:
                status, err = SPECIALISTS[name](claim, local), None
            except Exception as exc:
                status, err = StepStatus.EXTRACTION_FAILED, f"{type(exc).__name__}: {exc}"[:300]
            return name, local, status, round((time.perf_counter() - t0) * 1000, 2), err

        with ThreadPoolExecutor(max_workers=len(SPECIALISTS)) as pool:
            for name, local, status, ms, err in pool.map(run_specialist, SPECIALISTS):
                for e in local.evidences:
                    store.add(e)
                store.agent_status[name] = status
                trace.steps.append({"step": name, "status": status.value, "latency_ms": ms,
                                    "evidences": len(local.evidences), **({"error": err} if err else {})})

    def rag():
        itype = next((e.attributes["incident_type"] for e in store.find("incident_type")), None)
        for topic in TOPIC_QUERIES:
            hit = index.search(TOPIC_QUERIES[topic].format(incident=(itype or "incident").replace("_", " ")), k=1)[0]
            if hit.score >= 0.35:
                store.clauses.append(hit.model_copy(update={"query": f"[{topic}] {hit.query}"}))
    trace.run("contract_rag", rag)
    trace.run("consistency_audit", lambda: setattr(store, "consistency", analysis.audit_consistency(store)))
    trace.run("fraud_scoring", lambda: setattr(store, "fraud", analysis.score_fraud(store)))
    store.missing_evidence = analysis.required_evidence(store)

    # Blind arbiter: receives a frozen copy of the EvidenceStore and nothing else.
    blind_view = EvidenceStore.model_validate(store.model_dump())
    record, status = trace.run("arbiter", lambda: arbiter.decide(blind_view))
    if record is None:
        record = DecisionRecord(claim_id=store.claim_id, decision="undetermined", route="human_review",
                                fraud_score=store.fraud.score if store.fraud else 0.0, fraud_risk="unknown",
                                fraud_signals=[], eligible_amount_eur=None, citations=["ev-none"], confidence=0.0,
                                needs_human_review=True, explanation="Arbiter failed; routed to a human.",
                                status=StepStatus.EXTRACTION_FAILED)

    def check():
        bad = citations.invalid_citations(record, store, contract_ids)
        return StepStatus.CITATION_INVALID if bad else StepStatus.OK
    _, cstatus = trace.run("citation_validation", check)
    if cstatus == StepStatus.CITATION_INVALID:
        bad = citations.invalid_citations(record, store, contract_ids)
        record = record.model_copy(update={
            "decision": "undetermined", "route": "human_review", "needs_human_review": True,
            "status": StepStatus.CITATION_INVALID, "citations": [c for c in record.citations if c not in bad] or ["ev-none"],
            "explanation": f"Decision rejected: it cited unknown ids {bad}. Routed to a human."})

    llm_tele = {"used": False, "fallback": "disabled_by_caller"}
    if use_llm:
        allowed = set(record.citations)
        (text, llm_tele), _ = trace.run("llm_explanation", lambda: llm.explain(record, store, allowed))
        if text:
            record = record.model_copy(update={"explanation": text})

    contract_json = store.to_contract()
    try:
        jsonschema.validate(contract_json, SCHEMA)
        schema_ok = True
    except jsonschema.ValidationError as exc:
        schema_ok = False
        trace.steps.append({"step": "schema_validation", "status": "invalid_output", "error": exc.message[:300]})

    return {
        "decision": record.model_dump(mode="json"),
        "evidence_store": contract_json,
        "evidence_store_full": store.model_dump(mode="json"),
        "letter": letter.draft(record),
        "trace": trace.steps,
        "llm": llm_tele,
        "schema_valid": schema_ok,
        "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
        "intake_issues": claim.issues if claim else [],
    }
