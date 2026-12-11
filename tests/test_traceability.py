"""Traceability: citation validator, blind arbiter, schema contract."""

import copy
import json
import shutil

import jsonschema

from conftest import ROOT, SYN
from vericlaim import arbiter
from vericlaim.citations import CitationError, invalid_citations, validate
from vericlaim.orchestrator import process_claim
from vericlaim.schemas import DecisionRecord, EvidenceStore


def _run(cid, syn_claims, policies):
    return process_claim(syn_claims[cid], SYN, policies, use_llm=False)


def test_every_citation_exists(syn_claims, policies):
    for cid in syn_claims:
        res = _run(cid, syn_claims, policies)
        store = EvidenceStore.model_validate(res["evidence_store_full"])
        rec = DecisionRecord.model_validate(res["decision"])
        assert invalid_citations(rec, store, {"C-01", "C-02", "C-03", "C-04", "C-05"}) == []


def test_validator_rejects_invented_evidence(syn_claims, policies):
    res = _run("CLM-SYN-001", syn_claims, policies)
    store = EvidenceStore.model_validate(res["evidence_store_full"])
    rec = DecisionRecord.model_validate(res["decision"])
    forged = rec.model_copy(update={"citations": rec.citations + ["ev-made-up-witness"]})
    try:
        validate(forged, store, {"C-01", "C-05"})
        raise AssertionError("forged citation accepted")
    except CitationError as e:
        assert "ev-made-up-witness" in str(e)


def test_validator_rejects_unknown_or_unretrieved_clause(syn_claims, policies):
    res = _run("CLM-SYN-001", syn_claims, policies)
    store = EvidenceStore.model_validate(res["evidence_store_full"])
    rec = DecisionRecord.model_validate(res["decision"])
    assert invalid_citations(rec.model_copy(update={"citations": ["C-99"]}), store, {"C-01", "C-05"}) == ["C-99"]
    store.clauses = [c for c in store.clauses if c.clause_id != "C-05"]
    assert "C-05" in invalid_citations(rec, store, {"C-01", "C-05"})


def test_orchestrator_rejects_invalid_arbiter_output(syn_claims, policies, monkeypatch):
    real = arbiter.decide

    def lying(store):
        rec = real(store)
        return rec.model_copy(update={"citations": rec.citations + ["ev-ghost"]})
    monkeypatch.setattr(arbiter, "decide", lying)
    res = _run("CLM-SYN-001", syn_claims, policies)
    assert res["decision"]["status"] == "citation_invalid"
    assert res["decision"]["route"] == "human_review"
    assert any(s["step"] == "citation_validation" and s["status"] == "citation_invalid" for s in res["trace"])


def test_arbiter_is_blind_to_raw_files(syn_claims, policies, tmp_path):
    """Run the specialists, delete every raw file, then run the arbiter: same decision."""
    for f in (SYN.parent / "sample-claim").iterdir():
        shutil.copy(f, tmp_path / f.name)
    claim = copy.deepcopy(syn_claims["CLM-SYN-001"])
    claim["attachments"] = [a.replace("../sample-claim/", "") for a in claim["attachments"]]
    res = process_claim(claim, tmp_path, policies, use_llm=False)
    store = EvidenceStore.model_validate(res["evidence_store_full"])
    for f in tmp_path.iterdir():
        f.unlink()
    again = arbiter.decide(store)
    assert again.decision == res["decision"]["decision"] == "covered"
    assert again.citations == res["decision"]["citations"]
    # and the arbiter's only input type is the EvidenceStore
    assert list(arbiter.decide.__annotations__) == ["store", "return"]


def test_evidence_store_matches_starter_contract(syn_claims, policies):
    schema = json.loads((ROOT / "contracts/evidence-store.schema.json").read_text(encoding="utf-8"))
    for cid in syn_claims:
        jsonschema.validate(_run(cid, syn_claims, policies)["evidence_store"], schema)


def test_sample_claim_format_supported():
    claim = json.loads((ROOT / "data/sample-claim/claim.json").read_text(encoding="utf-8"))
    res = process_claim(claim, ROOT / "data/sample-claim", {}, use_llm=False)
    assert res["decision"]["decision"] == "covered"
    assert res["decision"]["eligible_amount_eur"] == 1550
