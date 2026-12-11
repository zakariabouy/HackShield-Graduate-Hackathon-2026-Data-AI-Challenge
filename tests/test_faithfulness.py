"""Faithfulness checker: the template passes, each planted error is caught, and the LLM gate
falls back to the template when the model writes something unfaithful."""

import pytest

from eval.run_llm_eval import KINDS, cited_rewrite, corrupt
from vericlaim import faithfulness as F
from vericlaim import llm
from vericlaim.orchestrator import process_claim
from vericlaim.schemas import DecisionRecord, EvidenceStore

from conftest import SYN


@pytest.fixture(scope="module")
def cases(syn_claims, policies):
    out = {}
    for cid, c in syn_claims.items():
        r = process_claim(c, SYN, policies, use_llm=False)
        out[cid] = (DecisionRecord.model_validate(r["decision"]), EvidenceStore.model_validate(r["evidence_store_full"]))
    return out


def ids(store):
    return {c.clause_id for c in store.clauses} | {"C-01", "C-02", "C-03", "C-04", "C-05"}


def test_template_and_cited_rewrite_are_faithful(cases):
    for rec, store in cases.values():
        assert F.check(rec, store, ids(store)).faithful, rec.explanation
        clean = rec.model_copy(update={"explanation": cited_rewrite(rec)})
        assert F.check(clean, store, ids(store)).faithful, clean.explanation


@pytest.mark.parametrize("kind", KINDS)
def test_planted_errors_are_caught(cases, kind):
    tried = 0
    for rec, store in cases.values():
        bad = corrupt(rec, store, cited_rewrite(rec), kind)
        if bad is None:
            continue
        tried += 1
        assert not F.check(rec.model_copy(update={"explanation": bad}), store, ids(store)).faithful, (kind, bad)
    if tried == 0:
        pytest.skip(f"no official case where {kind} applies")


def test_quoting_a_contract_rule_is_not_a_verdict(cases):
    rec, store = cases["CLM-SYN-001"]  # covered
    text = cited_rewrite(rec) + " Mechanical failure without an insured collision is excluded [C-01]."
    assert F.check(rec.model_copy(update={"explanation": text}), store, ids(store)).faithful


def test_llm_gate_falls_back_on_unfaithful_text(cases, monkeypatch, syn_claims, policies):
    rec, _ = cases["CLM-SYN-001"]
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setenv("LLM_BASE_URL", "http://fake")
    calls = []

    def fake_chat(messages, timeout=60.0):
        calls.append(messages)
        return "The repair costs 9999 EUR and the claim is fully covered [ev-pdf-repair-estimate-amount, C-01]."

    monkeypatch.setattr(llm, "_chat", fake_chat)
    r = process_claim(syn_claims["CLM-SYN-001"], SYN, policies, use_llm=True)
    assert len(calls) == 2  # one retry with the problems listed
    assert "not faithful" in calls[1][-1]["content"]
    assert r["llm"]["used"] is False and r["llm"]["fallback"] == "unfaithful"
    assert any("ungrounded_value:9999" in p for p in r["llm"]["rejected"][0])
    assert r["decision"]["explanation"] == rec.explanation and r["decision"]["decision"] == rec.decision


def test_llm_gate_accepts_faithful_text(cases, monkeypatch, syn_claims, policies):
    rec, _ = cases["CLM-SYN-001"]
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setenv("LLM_BASE_URL", "http://fake")
    monkeypatch.setattr(llm, "_chat", lambda messages, timeout=60.0: cited_rewrite(rec))
    r = process_claim(syn_claims["CLM-SYN-001"], SYN, policies, use_llm=True)
    assert r["llm"]["used"] is True and r["llm"]["attempts"] == 1
    assert r["decision"]["explanation"] == cited_rewrite(rec)
