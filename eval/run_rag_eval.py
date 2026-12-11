"""Retrieval (RAG) evaluation of the contract index: Recall@K, Precision@K, Hit@K, MRR, nDCG@K,
abstention, and retrieval inside the pipeline (context recall / precision on the hold-out).

Queries: eval/data/rag_queries.json. They come from three sources:
* the pipeline's own topic queries for several incident types;
* questions written as a claims handler would ask them, in English and French;
* questions the 5-clause contract does not answer, where retrieval should abstain (best score below
  ``MIN_SCORE``).

Each query has graded relevance labels (2 = governing clause, 1 = related clause).

Run:  python -m eval.run_rag_eval     ->  results/rag_metrics.{md,json}
With sentence-transformers installed and VERICLAIM_DENSE_MODEL set (or the cached
intfloat/multilingual-e5-base), the BM25 + dense variant is measured as well.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.run_eval import _load, wilson  # noqa: E402
from vericlaim.contract_rag import MIN_SCORE, ContractIndex, parse_contract  # noqa: E402
from vericlaim.orchestrator import DEFAULT_CONTRACT, process_claim  # noqa: E402

QUERIES = ROOT / "eval" / "data" / "rag_queries.json"
RESULTS = ROOT / "results"
KS = (1, 3, 5)
DENSE_DEFAULT = "intfloat/multilingual-e5-base"


# --------------------------------------------------------------------------- metric formulas

def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / k


def hit_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    return float(bool(set(ranked[:k]) & set(relevant)))


def reciprocal_rank(ranked: list[str], relevant: dict[str, int]) -> float:
    return next((1 / (i + 1) for i, c in enumerate(ranked) if c in relevant), 0.0)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Graded nDCG with gain 2^rel - 1."""
    dcg = sum((2 ** relevant.get(c, 0) - 1) / math.log2(i + 2) for i, c in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


# --------------------------------------------------------------------------- query benchmark

def run_queries(index: ContractIndex, queries: list[dict]) -> list[dict]:
    rows = []
    n = len(index.clauses)
    for q in queries:
        hits = index.search(q["query"], k=n)
        rows.append({**q, "ranked": [h.clause_id for h in hits], "scores": [h.score for h in hits],
                     "top_score": hits[0].score if hits else 0.0})
    return rows


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["relevant"]]
    no_answer = [r for r in rows if not r["relevant"]]
    out: dict = {"queries": len(rows), "answerable": len(answerable), "no_answer": len(no_answer)}
    for k in KS:
        out[f"recall@{k}"] = mean([recall_at_k(r["ranked"], r["relevant"], k) for r in answerable])
        out[f"precision@{k}"] = mean([precision_at_k(r["ranked"], r["relevant"], k) for r in answerable])
        out[f"hit@{k}"] = mean([hit_at_k(r["ranked"], r["relevant"], k) for r in answerable])
        out[f"ndcg@{k}"] = mean([ndcg_at_k(r["ranked"], r["relevant"], k) for r in answerable])
    out["mrr"] = mean([reciprocal_rank(r["ranked"], r["relevant"]) for r in answerable])
    hits1 = sum(hit_at_k(r["ranked"], r["relevant"], 1) for r in answerable)
    out["hit@1_ci95"] = wilson(int(hits1), len(answerable)) if answerable else None
    # Abstention at the pipeline threshold: "abstain" is the positive class.
    abstain_right = sum(r["top_score"] < MIN_SCORE for r in no_answer)
    abstain_wrong = sum(r["top_score"] < MIN_SCORE for r in answerable)
    out["answered_when_answerable"] = mean([float(r["top_score"] >= MIN_SCORE) for r in answerable])
    out["abstention_recall"] = abstain_right / len(no_answer) if no_answer else None
    out["abstention_precision"] = (abstain_right / (abstain_right + abstain_wrong)
                                   if abstain_right + abstain_wrong else None)
    return out


def breakdown(rows: list[dict], key: str) -> dict:
    return {v: summarise([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}


# --------------------------------------------------------------------------- pipeline retrieval

def pipeline_context(split: str = "holdout") -> dict:
    """Retrieved clauses (store.clauses) and cited clauses vs the labels' required citations."""
    d = ROOT / "data" / "generated" / split
    claims, policies, exp = _load(d)
    ctx_r, ctx_p, cite_r, cite_p = [], [], [], []
    n_retrieved = []
    for c in claims:
        req = {x for x in exp[c["claim_id"]].get("required_citations", []) if not x.startswith("ev-")}
        res = process_claim(c, d, policies, use_llm=False)
        retrieved = {h["clause_id"] for h in res["evidence_store_full"]["clauses"]}
        cited = {x for x in res["decision"]["citations"] if not x.startswith("ev-")}
        n_retrieved.append(len(retrieved))
        if req:
            ctx_r.append(len(req & retrieved) / len(req))
            cite_r.append(len(req & cited) / len(req))
        if retrieved and req:
            ctx_p.append(len(req & retrieved) / len(retrieved))
        if cited and req:
            cite_p.append(len(req & cited) / len(cited))
    return {"split": split, "claims": len(claims), "claims_with_required_clause": len(ctx_r),
            "context_recall": mean(ctx_r), "context_precision": mean(ctx_p),
            "cited_clause_recall": mean(cite_r), "cited_clause_precision": mean(cite_p),
            "mean_clauses_retrieved": mean(n_retrieved)}


# --------------------------------------------------------------------------- report

def _p(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def dense_model() -> str | None:
    if not importlib.util.find_spec("sentence_transformers"):
        return None
    name = os.environ.get("VERICLAIM_DENSE_MODEL") or DENSE_DEFAULT
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(name, local_files_only=True)
        return name
    except Exception:
        return None


def main() -> int:
    data = json.loads(QUERIES.read_text(encoding="utf-8"))
    queries = data["queries"]
    clauses = parse_contract(DEFAULT_CONTRACT)
    systems = {}
    saved = os.environ.pop("VERICLAIM_DENSE_MODEL", None)
    rows = {"bm25": run_queries(ContractIndex(clauses), queries)}
    dense = dense_model()
    if dense:
        os.environ["VERICLAIM_DENSE_MODEL"] = dense
        rows["bm25+dense"] = run_queries(ContractIndex(clauses), queries)
        os.environ.pop("VERICLAIM_DENSE_MODEL")
    if saved:
        os.environ["VERICLAIM_DENSE_MODEL"] = saved
    for name, r in rows.items():
        systems[name] = {"overall": summarise(r), "by_lang": breakdown(r, "lang"), "by_source": breakdown(r, "source")}
    pipe = pipeline_context("holdout")
    misses = [{"id": r["id"], "query": r["query"], "relevant": r["relevant"], "ranked": r["ranked"][:3],
               "top_score": r["top_score"]}
              for r in rows["bm25"] if (r["relevant"] and r["ranked"][0] not in r["relevant"])
              or (not r["relevant"] and r["top_score"] >= MIN_SCORE)]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "rag_metrics.json").write_text(json.dumps(
        {"contract_clauses": len(clauses), "min_score": MIN_SCORE, "dense_model": dense, "systems": systems,
         "pipeline": pipe, "bm25_errors": misses}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    o = systems["bm25"]["overall"]
    L = ["# Retrieval (RAG) evaluation", "",
         f"Generated by `python -m eval.run_rag_eval`. Contract: {len(clauses)} clauses (C-01 to C-05). "
         f"{o['queries']} labelled queries ({o['answerable']} answerable, {o['no_answer']} the contract does not "
         f"answer) from `eval/data/rag_queries.json`.", "",
         f"**With only {len(clauses)} clauses these scores are close to their ceiling:** Recall@5 is 100% by "
         "construction and Precision@K is bounded by the number of relevant clauses per query (mostly one). "
         "Hit@1, MRR and abstention are the informative figures.", "",
         "| System | Hit@1 (95% CI) | MRR | nDCG@3 | Recall@1 | Recall@3 | Precision@1 | Precision@3 | "
         "Answers when answerable | Abstains when it should | Abstention precision |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in systems.items():
        x = s["overall"]
        ci = x["hit@1_ci95"]
        L.append(f"| {name} | {_p(x['hit@1'])} ({ci[0]:.0%}–{ci[1]:.0%}) | {x['mrr']:.3f} | {x['ndcg@3']:.3f} | "
                 f"{_p(x['recall@1'])} | {_p(x['recall@3'])} | {_p(x['precision@1'])} | {_p(x['precision@3'])} | "
                 f"{_p(x['answered_when_answerable'])} | {_p(x['abstention_recall'])} | {_p(x['abstention_precision'])} |")
    if not dense:
        L.append("| bm25+dense | not run: sentence-transformers or the dense model is not installed | | | | | | | | | |")
    L += ["", "**By query source and language (BM25)**", "",
          "| Group | Queries | Hit@1 | MRR | Recall@3 | Abstains when it should |", "|---|---:|---:|---:|---:|---:|"]
    for key in ("by_source", "by_lang"):
        for g, x in systems["bm25"][key].items():
            L.append(f"| {g} | {x['queries']} | {_p(x['hit@1'])} | "
                     f"{'n/a' if x['mrr'] is None else format(x['mrr'], '.3f')} | {_p(x['recall@3'])} | "
                     f"{_p(x['abstention_recall'])} |")
    L += ["", "**Retrieval inside the pipeline (hold-out, "
          f"{pipe['claims']} claims, {pipe['claims_with_required_clause']} with a required clause)**", "",
          "| Measure | Value |", "|---|---:|",
          f"| Context recall: required clauses among the retrieved ones | {_p(pipe['context_recall'])} |",
          f"| Context precision: retrieved clauses that are required | {_p(pipe['context_precision'])} |",
          f"| Cited-clause recall: required clauses cited by the decision | {_p(pipe['cited_clause_recall'])} |",
          f"| Cited-clause precision: cited clauses that are required | {_p(pipe['cited_clause_precision'])} |",
          f"| Clauses retrieved per claim (mean) | {pipe['mean_clauses_retrieved']:.2f} |", "",
          "The pipeline retrieves one clause per topic (coverage, exclusion, evidence, fraud, deductible) and the "
          "arbiter cites only those that govern its decision, so context precision is low by design and "
          "cited-clause precision is the figure that matters.", ""]
    if misses:
        L += ["**BM25 errors** (wrong first clause, or an answer where the contract is silent)", "",
              "| Query | Expected | Top 3 | Top score |", "|---|---|---|---:|"]
        for m in misses:
            L.append(f"| {m['query']} | {', '.join(m['relevant']) or 'abstain'} | {', '.join(m['ranked'])} | "
                     f"{m['top_score']:.2f} |")
    (RESULTS / "rag_metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
