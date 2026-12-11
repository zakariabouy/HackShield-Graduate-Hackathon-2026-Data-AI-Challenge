"""The perturbation matrix on the official cases (eval/perturb.py) must hold entirely."""

import pytest

from eval import perturb


@pytest.fixture(scope="module")
def rows():
    return perturb.run()


def test_matrix_is_large_enough(rows):
    assert len(rows) >= 250
    assert len({r["perturbation"] for r in rows}) >= 70
    assert sum(r["group"] == "prompt injection" for r in rows) >= 15


def test_no_crash_and_invariants_hold(rows):
    bad = {r["claim_id"]: r["invariant_violations"] for r in rows if r["invariant_violations"]}
    assert not bad, bad


def test_expected_or_safe_outcome(rows):
    bad = {r["claim_id"]: (r["expected"], r["decision"], r["route"]) for r in rows if not r["expected_ok"]}
    assert not bad, bad


def test_broken_claim_file_is_never_decided_automatically(rows):
    for r in rows:
        if r["status"] == "invalid_input":
            assert r["route"] == "human_review" and r["decision"] == "undetermined", r["claim_id"]
