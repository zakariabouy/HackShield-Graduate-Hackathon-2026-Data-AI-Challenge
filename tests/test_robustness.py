"""Perturbations: missing file, changed date, unreadable file, model unavailable."""

import copy
import shutil

import pytest

from conftest import SYN
from vericlaim.orchestrator import process_claim


@pytest.fixture
def workdir(tmp_path):
    for f in (SYN.parent / "sample-claim").iterdir():
        shutil.copy(f, tmp_path / f.name)
    return tmp_path


def _claim(syn_claims, cid="CLM-SYN-001"):
    c = copy.deepcopy(syn_claims[cid])
    c["attachments"] = [a.replace("../sample-claim/", "") for a in c["attachments"]]
    return c


def test_missing_estimate_goes_to_human(syn_claims, policies, workdir):
    c = _claim(syn_claims)
    c["attachments"].remove("repair-estimate.txt")
    d = process_claim(c, workdir, policies, use_llm=False)["decision"]
    assert (d["decision"], d["route"]) == ("undetermined", "human_review")
    assert "C-03" in d["citations"]


def test_attachment_listed_but_absent(syn_claims, policies, workdir):
    c = _claim(syn_claims)
    c["attachments"].append("does-not-exist.pdf")
    res = process_claim(c, workdir, policies, use_llm=False)
    assert any(i["code"] == "attachment_missing" for i in res["intake_issues"])
    assert res["decision"]["decision"] == "covered"  # the other evidence is sufficient


def test_corrupt_pdf_is_explicit(syn_claims, policies, workdir):
    (workdir / "bad.pdf").write_bytes(b"\x00\x01garbage" * 50)
    c = _claim(syn_claims)
    c["attachments"][1] = "bad.pdf"
    res = process_claim(c, workdir, policies, use_llm=False)
    assert res["decision"]["route"] == "human_review"
    assert any(e["evidence_id"].endswith("-unreadable") for e in res["evidence_store"]["evidences"])
    assert any(s["step"] == "document_agent" and s["status"] in ("extraction_failed", "low_quality") for s in res["trace"])


def test_unreadable_image(syn_claims, policies, workdir):
    (workdir / "photo.png").write_bytes(b"\x89PNG broken")
    c = _claim(syn_claims)
    c["attachments"][0] = "photo.png"
    d = process_claim(c, workdir, policies, use_llm=False)["decision"]
    assert d["route"] == "human_review"


def test_date_shift_creates_contradiction(syn_claims, policies, workdir):
    c = _claim(syn_claims)
    c["incident"]["date"] = "2026-11-25"  # estimate (2026-11-18) now predates the incident
    d = process_claim(c, workdir, policies, use_llm=False)["decision"]
    assert d["route"] == "fraud_review" and d["decision"] == "undetermined"
    assert "C-04" in d["citations"]


def test_invalid_input_is_observable(syn_claims, policies, workdir):
    c = _claim(syn_claims)
    del c["incident"]["date"]
    res = process_claim(c, workdir, policies, use_llm=False)
    assert res["decision"]["status"] == "invalid_input"
    assert res["trace"][0]["status"] == "invalid_input"


def test_specialist_crash_does_not_stop_graph(syn_claims, policies, workdir, monkeypatch):
    from vericlaim import orchestrator

    def boom(claim, store):
        raise RuntimeError("vision service down")
    monkeypatch.setitem(orchestrator.SPECIALISTS, "image_agent", boom)
    res = process_claim(_claim(syn_claims), workdir, policies, use_llm=False)
    assert any(s["step"] == "image_agent" and s["status"] == "extraction_failed" for s in res["trace"])
    assert res["decision"]["route"] == "human_review"


def test_llm_unavailable_falls_back(syn_claims, policies, workdir, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("LLM_MODEL", "any")
    res = process_claim(_claim(syn_claims), workdir, policies, use_llm=True)
    assert res["llm"]["used"] is False and res["llm"]["fallback"].startswith("llm_error")
    assert res["decision"]["decision"] == "covered"


def test_llm_invented_citation_is_rejected(syn_claims, policies, workdir, monkeypatch):
    from vericlaim import llm

    monkeypatch.setenv("LLM_BASE_URL", "http://x")
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setattr(llm, "_chat", lambda msgs, timeout=60: "Covered thanks to the witness [ev-witness-statement, C-01].")
    res = process_claim(_claim(syn_claims), workdir, policies, use_llm=True)
    assert res["llm"]["used"] is False and res["llm"]["fallback"] == "citation_invalid"
    assert "ev-witness-statement" not in res["decision"]["explanation"]
