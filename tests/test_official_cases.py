"""The four mandatory cases from EVALUATOR_GUIDE.md."""

import pytest

from conftest import SYN
from vericlaim.orchestrator import process_claim


@pytest.mark.parametrize("cid", ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"])
def test_expected_outcome(cid, syn_claims, syn_expected, policies):
    res = process_claim(syn_claims[cid], SYN, policies, use_llm=False)
    d, exp = res["decision"], syn_expected[cid]
    assert d["decision"] == exp["coverage_decision"]
    assert d["route"] == exp["route"]
    assert set(exp["required_citations"]) <= set(d["citations"])
    if exp["fraud_risk"] != "unknown":
        assert d["fraud_risk"] == exp["fraud_risk"]
    assert res["schema_valid"]


def test_syn001_amount_and_deductible(syn_claims, policies):
    d = process_claim(syn_claims["CLM-SYN-001"], SYN, policies, use_llm=False)["decision"]
    assert d["eligible_amount_eur"] == 1550
    assert "ev-pdf-repair-estimate-amount" in d["citations"]
    assert d["fraud_score"] < 0.3 and not d["needs_human_review"]


def test_syn002_no_invented_conclusion(syn_claims, policies):
    d = process_claim(syn_claims["CLM-SYN-002"], SYN, policies, use_llm=False)["decision"]
    assert d["eligible_amount_eur"] is None
    assert "fraud" not in d["explanation"].lower() or "does not indicate fraud" in d["explanation"]


def test_syn003_flags_contradictions_without_accusing(syn_claims, policies):
    res = process_claim(syn_claims["CLM-SYN-003"], SYN, policies, use_llm=False)
    codes = {i.split(":")[0] for i in res["evidence_store"]["consistency"]["issues"]}
    assert res["evidence_store"]["consistency"]["status"] == "inconsistent"
    assert any("before the declared incident" in i for i in res["evidence_store"]["consistency"]["issues"])
    assert any("ratio" in i for i in res["evidence_store"]["consistency"]["issues"])
    assert res["decision"]["decision"] != "not_covered"  # no automatic accusation / refusal
    assert "not proof of fraud" in res["decision"]["explanation"]
    assert codes
