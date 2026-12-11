"""Retrieval metric formulas on hand-computed examples, and the benchmark itself."""

import math

import pytest

from eval.run_rag_eval import (hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, run_queries,
                               summarise)

RANKED = ["C-02", "C-01", "C-04", "C-03", "C-05"]


def test_recall_precision_hit():
    rel = {"C-01": 2, "C-04": 1}
    assert recall_at_k(RANKED, rel, 1) == 0
    assert recall_at_k(RANKED, rel, 2) == 0.5
    assert recall_at_k(RANKED, rel, 3) == 1
    assert precision_at_k(RANKED, rel, 3) == pytest.approx(2 / 3)
    assert hit_at_k(RANKED, rel, 1) == 0 and hit_at_k(RANKED, rel, 2) == 1


def test_mrr_and_ndcg():
    assert reciprocal_rank(RANKED, {"C-04": 2}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"C-09": 2}) == 0
    # gains 2^2-1=3 at rank 2, 2^1-1=1 at rank 3; ideal: 3 at rank 1, 1 at rank 2
    dcg = 3 / math.log2(3) + 1 / math.log2(4)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, {"C-01": 2, "C-04": 1}, 3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["C-01", "C-04"], {"C-01": 2, "C-04": 1}, 2) == pytest.approx(1.0)


def test_abstention_counts_only_threshold():
    rows = [{"relevant": {"C-01": 2}, "ranked": RANKED, "top_score": 0.9, "lang": "en", "source": "x"},
            {"relevant": {}, "ranked": RANKED, "top_score": 0.1, "lang": "en", "source": "x"},
            {"relevant": {}, "ranked": RANKED, "top_score": 0.8, "lang": "en", "source": "x"}]
    s = summarise(rows)
    assert s["abstention_recall"] == 0.5 and s["abstention_precision"] == 1.0
    assert s["answered_when_answerable"] == 1.0


def test_bm25_finds_the_governing_clause_for_pipeline_queries():
    import json
    from pathlib import Path

    from vericlaim.contract_rag import ContractIndex, parse_contract
    from vericlaim.orchestrator import DEFAULT_CONTRACT

    root = Path(__file__).resolve().parents[1]
    qs = [q for q in json.loads((root / "eval/data/rag_queries.json").read_text())["queries"] if q["source"] == "pipeline"]
    rows = run_queries(ContractIndex(parse_contract(DEFAULT_CONTRACT)), qs)
    assert summarise(rows)["hit@1"] == 1.0
