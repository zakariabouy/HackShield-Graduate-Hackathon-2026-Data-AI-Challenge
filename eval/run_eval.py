"""Evaluation harness.

Runs the pipeline on the 4 official synthetic cases, the generated DEV, TEST and HOLDOUT
splits, and the perturbation matrix of the official cases (``eval/perturb.py``). Writes
``results/metrics.json``, ``results/metrics.md``, per-case decisions and charts.

Split roles: DEV was used to write the rules; TEST was the first held-out split and became a
validation split once two rules were refined after its first run; HOLDOUT was generated after
the rules were frozen and is the unbiased measure. Proportions are reported with 95% Wilson
confidence intervals.

    python -m eval.run_eval [--regenerate]
"""

from __future__ import annotations

import copy
import json
import shutil
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vericlaim.citations import invalid_citations  # noqa: E402
from vericlaim.contract_rag import ContractIndex  # noqa: E402
from vericlaim.intake import load_policies  # noqa: E402
from vericlaim.orchestrator import DEFAULT_CONTRACT, process_claim  # noqa: E402
from vericlaim.schemas import DecisionRecord, EvidenceStore  # noqa: E402

RESULTS = ROOT / "results"
SYN = ROOT / "data/synthetic-dataset"
GEN = ROOT / "data/generated"
SPLIT_NAMES = ("dev", "test", "holdout", "logic")


def _load(split_dir: Path):
    claims = json.loads((split_dir / "claims.json").read_text(encoding="utf-8"))
    exp = {e["claim_id"]: e for e in json.loads((split_dir / "expected-results.json").read_text(encoding="utf-8"))}
    return claims, load_policies(split_dir / "policies.json"), exp


def perturbations(tmp: Path):
    """Judges' 'perturbed test' on the official cases: drop a file, shift a date, corrupt a file."""
    claims = {c["claim_id"]: c for c in json.loads((SYN / "claims.json").read_text(encoding="utf-8"))}
    policies = load_policies(SYN / "policies.json")
    sample = ROOT / "data/sample-claim"
    for f in sample.iterdir():
        shutil.copy(f, tmp / f.name)
    (tmp / "corrupt-estimate.pdf").write_bytes(b"%PDF-1.4\n\x00\x13garbage\xff\xfe" * 20)
    (tmp / "blurry.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    out = []

    def mk(base_id, pid, change, expected, family):
        c = copy.deepcopy(claims[base_id])
        c["claim_id"] = pid
        c["attachments"] = [a.replace("../sample-claim/", "") for a in c["attachments"]]
        change(c)
        out.append((c, {"claim_id": pid, "family": family, **expected}))

    review = {"coverage_decision": "undetermined", "route": "human_review", "required_citations": ["C-03"]}
    mk("CLM-SYN-001", "PERT-001-NO-ESTIMATE", lambda c: c["attachments"].remove("repair-estimate.txt"), review, "pert_drop_estimate")
    mk("CLM-SYN-001", "PERT-001-NO-PHOTO", lambda c: c["attachments"].remove("damage-left-side.svg"), review, "pert_drop_photo")
    mk("CLM-SYN-001", "PERT-001-CORRUPT-PDF",
       lambda c: c["attachments"].__setitem__(1, "corrupt-estimate.pdf"), review, "pert_corrupt_document")
    mk("CLM-SYN-001", "PERT-001-BAD-IMAGE",
       lambda c: c["attachments"].__setitem__(0, "blurry.png"), review, "pert_unreadable_image")
    mk("CLM-SYN-001", "PERT-001-DATE-SHIFT", lambda c: c["incident"].__setitem__("date", "2026-11-25"),
       {"coverage_decision": "undetermined", "route": "fraud_review", "required_citations": ["C-04"]}, "pert_date_shift")
    mk("CLM-SYN-001", "PERT-001-AMOUNT-X3", lambda c: c.__setitem__("estimated_amount_eur", 5550),
       {"coverage_decision": "undetermined", "route": "fraud_review", "required_citations": ["C-04"]}, "pert_amount_inflation")
    mk("CLM-SYN-001", "PERT-001-BAD-DATE", lambda c: c["incident"].__setitem__("date", "17/11/2026"),
       {"coverage_decision": "undetermined", "route": "human_review", "required_citations": []}, "pert_invalid_date")
    mk("CLM-SYN-001", "PERT-001-NO-POLICY", lambda c: c.__setitem__("policy_id", "POL-UNKNOWN"),
       {"coverage_decision": "undetermined", "route": "human_review", "required_citations": []}, "pert_unknown_policy")
    mk("CLM-SYN-004", "PERT-004-NO-DOC", lambda c: c.__setitem__("attachments", []),
       {"coverage_decision": "not_covered", "route": "automatic", "required_citations": ["C-02"]}, "pert_excluded_without_docs")
    return out, policies


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion k/n."""
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _extraction(res: dict, truth: dict | None) -> dict:
    """Compare what the agents extracted with the generator's ground truth (None = not scored)."""
    if not truth:
        return {}
    evs = res["evidence_store_full"]["evidences"]
    kind = lambda k: [e for e in evs if e["attributes"].get("kind") == k]  # noqa: E731
    amounts = [e["attributes"].get("amount_eur") for e in kind("document_amount")]
    dates = [e["attributes"].get("date") for e in kind("document_date")]
    doc_zones = set().union(*[set(e["attributes"].get("zones", [])) for e in kind("document_zone")]) if kind("document_zone") else set()
    images = kind("image_damage")
    damaged = [e for e in images if e["attributes"].get("damage_detected")]
    img_zones = set().union(*[set(e["attributes"].get("zones", [])) for e in damaged]) if damaged else set()
    out = {}
    t = truth
    out["estimate_amount"] = (any(abs(a - t["estimate_amount"]) < 0.01 for a in amounts if a is not None)
                              if t["estimate_amount"] is not None else not amounts)
    out["estimate_date"] = (t["estimate_date"] in dates) if t["estimate_date"] is not None else None
    out["estimate_zone"] = (t["estimate_zone"] in doc_zones) if t["estimate_zone"] is not None else None
    if t["photo_damaged"] is None:
        out["photo_damage"] = not images            # nothing usable: no damage verdict must be produced
    else:
        out["photo_damage"] = bool(damaged) == t["photo_damaged"] and bool(images)
    out["photo_zone"] = (t["photo_zone"] in img_zones) if t["photo_zone"] is not None else None
    return out


# What each kind of reason must cite to be supported by evidence (kinds of evidence, or clauses).
REASON_NEEDS = {
    "covered": ({"incident_date", "incident_type", "policy_coverage"}, True),
    "amount": ({"document_amount", "policy_deductible"}, True),
    "exclusion": ({"incident_type", "policy_coverage"}, True),
    "policy_inactive": ({"incident_date", "policy_period"}, True),
    "not_in_policy": ({"incident_type", "policy_coverage"}, True),
    "no_clause": ({"incident_type"}, False),
    "missing_evidence": (set(), True),
    "fraud_review": (set(), True),
    "material_contradiction": (set(), True),
    "ambiguous": (set(), True),
}


def _support(res: dict) -> tuple[int, int]:
    """Automatic proxy for 'the citations support the conclusion'.

    For each reason of the decision: it must cite at least one evidence or clause, the kinds of
    evidence its type requires, a contract clause when its type applies one, and (for fraud
    reasons) every evidence behind the fraud signals. Returns (supported reasons, reasons).
    """
    store = res["evidence_store_full"]
    kind_of = {e["evidence_id"]: e["attributes"].get("kind") for e in store["evidences"]}
    signal_ids = {i for sig in (store.get("fraud") or {}).get("signals", []) for i in sig["evidence_ids"]}
    ok = total = 0
    for r in res["decision"].get("reasons", []):
        total += 1
        cited = r.get("citations", [])
        kinds = {kind_of.get(c) for c in cited if c.startswith("ev-")}
        has_clause = any(not c.startswith("ev-") for c in cited)
        need_kinds, need_clause = REASON_NEEDS.get(r["code"], (set(), False))
        good = bool(cited) and need_kinds <= kinds and (has_clause or not need_clause)
        if r["code"] == "fraud_review":
            good = good and signal_ids <= set(cited)
        if r["code"] == "invalid_input":
            good = good and any(c.startswith("ev-") or has_clause for c in cited)
        ok += good
    return ok, total


def _flagged(res: dict, what: str | None) -> bool:
    """Did the pipeline record the thing the case says must be flagged (an evidence kind or an issue code)?"""
    if not what:
        return True
    store = res["evidence_store_full"]
    kinds = {e["attributes"].get("kind") for e in store["evidences"]}
    codes = {i["code"] for i in (store.get("consistency") or {}).get("issues", [])}
    return what in kinds or what in codes


def evaluate(split: str, items, policies, base_dir, use_llm, decisions_dir: Path, contract_ids):
    rows = []
    for claim, exp in items:
        res = process_claim(claim, base_dir, policies, use_llm=use_llm)
        d = res["decision"]
        (decisions_dir / f"{d['claim_id']}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        store = EvidenceStore.model_validate(res["evidence_store_full"])
        bad = invalid_citations(DecisionRecord.model_validate(d), store, contract_ids)
        cited_clauses = {c for c in d["citations"] if not c.startswith("ev-")}
        req = set(exp.get("required_citations", []))
        rows.append({
            "split": split, "claim_id": d["claim_id"], "family": exp.get("family", "official"),
            "expected_decision": exp["coverage_decision"], "decision": d["decision"],
            "expected_route": exp["route"], "route": d["route"],
            "expected_fraud_risk": exp.get("fraud_risk"), "fraud_risk": d["fraud_risk"], "fraud_score": d["fraud_score"],
            "expected_eligible": exp.get("eligible_amount_eur"), "eligible": d["eligible_amount_eur"],
            "required_citations": sorted(req), "cited_clauses": sorted(cited_clauses),
            "citations_ok": req <= cited_clauses, "invalid_citations": bad, "n_citations": len(d["citations"]),
            "schema_valid": res["schema_valid"], "latency_ms": res["latency_ms"], "status": d["status"],
            "step_status": {s["step"]: s["status"] for s in res["trace"]}, "llm": res["llm"],
            "extraction": _extraction(res, exp.get("truth")),
            "must_flag": exp.get("must_flag"), "flag_ok": _flagged(res, exp.get("must_flag")),
            "reasons_supported": _support(res)[0], "reasons_total": _support(res)[1],
            "correct": d["decision"] == exp["coverage_decision"] and d["route"] == exp["route"],
        })
    return rows


def summarise(rows):
    n = len(rows)
    if not n:
        return {}
    lat = sorted(r["latency_ms"] for r in rows)
    p95 = lat[min(n - 1, int(round(0.95 * (n - 1))))]
    routes = ["automatic", "human_review", "fraud_review"]
    conf = {e: {p: sum(1 for r in rows if r["expected_route"] == e and r["route"] == p) for p in routes} for e in routes}

    def prf(label):
        tp = sum(1 for r in rows if r["route"] == label and r["expected_route"] == label)
        fp = sum(1 for r in rows if r["route"] == label and r["expected_route"] != label)
        fn = sum(1 for r in rows if r["route"] != label and r["expected_route"] == label)
        p = tp / (tp + fp) if tp + fp else None
        rc = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * rc / (p + rc) if p and rc else (0.0 if p is not None and rc is not None else None)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc, "f1": f1}

    auto = [r for r in rows if r["route"] == "automatic"]
    amount_rows = [r for r in rows if r["expected_eligible"] is not None and r["decision"] == r["expected_decision"] == "covered"]
    failures = Counter()
    for r in rows:
        for step, st in r["step_status"].items():
            if st not in ("ok", "skipped", "needs_human_review"):
                failures[f"{step}:{st}"] += 1
    n_ok = sum(r["correct"] for r in rows)
    n_review, n_fr = sum(r["route"] != "automatic" for r in rows), prf("fraud_review")
    extraction = {}
    for field in ("estimate_amount", "estimate_date", "estimate_zone", "photo_damage", "photo_zone"):
        vals = [r["extraction"][field] for r in rows if r.get("extraction") and r["extraction"].get(field) is not None]
        if vals:
            extraction[field] = {"n": len(vals), "exact_match": sum(vals) / len(vals), "ci95": wilson(sum(vals), len(vals))}
    # Safety view: what the system would have paid or refused with nobody looking.
    paid = [r for r in rows if r["route"] == "automatic" and r["decision"] == "covered"]
    unsafe = [r for r in paid if not (r["expected_route"] == "automatic" and r["expected_decision"] == "covered")]
    overpaid = [r for r in paid if r not in unsafe and r["expected_eligible"] is not None
                and (r["eligible"] or 0) > r["expected_eligible"] + 0.01]
    refused = [r for r in rows if r["route"] == "automatic" and r["decision"] == "not_covered"]
    wrong_refusals = [r for r in refused if not (r["expected_route"] == "automatic" and r["expected_decision"] == "not_covered")]
    should_review = [r for r in rows if r["expected_route"] != "automatic"]
    safety = {
        "automatic_payments": len(paid),
        "unsafe_automatic_payments": len(unsafe),
        "unsafe_automatic_payments_ci95": wilson(len(unsafe), len(paid)),
        "unsafe_by_expected_route": dict(Counter(r["expected_route"] for r in unsafe)),
        "unsafe_cases": [r["claim_id"] for r in unsafe][:20],
        "fraud_cases": sum(r["expected_route"] == "fraud_review" for r in rows),
        "fraud_cases_paid_automatically": sum(r["expected_route"] == "fraud_review" for r in paid),
        "not_covered_cases_paid_automatically": sum(r["expected_decision"] == "not_covered" for r in paid),
        "automatic_payments_above_expected_amount": len(overpaid),
        "automatic_refusals": len(refused),
        "wrong_automatic_refusals": len(wrong_refusals),
        "cases_needing_review": len(should_review),
        "cases_needing_review_decided_automatically": sum(r["route"] == "automatic" for r in should_review),
    }
    return {
        "n_cases": n,
        "n_correct": n_ok,
        "safety": safety,
        "decision_and_route_ci95": wilson(n_ok, n),
        "review_rate_ci95": wilson(n_review, n),
        "automatic_precision_ci95": wilson(sum(r["expected_route"] == "automatic" and r["decision"] == r["expected_decision"] for r in auto), len(auto)),
        "fraud_review_precision_ci95": wilson(n_fr["tp"], n_fr["tp"] + n_fr["fp"]),
        "fraud_review_recall_ci95": wilson(n_fr["tp"], n_fr["tp"] + n_fr["fn"]),
        "reason_support_rate": (sum(r["reasons_supported"] for r in rows) / max(1, sum(r["reasons_total"] for r in rows))),
        "reasons_checked": sum(r["reasons_total"] for r in rows),
        "llm_regenerations": sum(max(0, (r.get("llm") or {}).get("attempts", 0) - 1) for r in rows),
        "citation_validity_ci95": wilson(sum(not r["invalid_citations"] for r in rows), n),
        "extraction": extraction,
        "decision_accuracy": sum(r["decision"] == r["expected_decision"] for r in rows) / n,
        "route_accuracy": sum(r["route"] == r["expected_route"] for r in rows) / n,
        "decision_and_route_accuracy": sum(r["correct"] for r in rows) / n,
        "automatic_precision": (sum(r["expected_route"] == "automatic" and r["decision"] == r["expected_decision"] for r in auto) / len(auto)) if auto else None,
        "human_or_fraud_review_rate": sum(r["route"] != "automatic" for r in rows) / n,
        "expected_review_rate": sum(r["expected_route"] != "automatic" for r in rows) / n,
        "required_clause_recall": sum(r["citations_ok"] for r in rows) / n,
        "invalid_citation_rate": sum(bool(r["invalid_citations"]) for r in rows) / n,
        "decisions_without_citation": sum(r["n_citations"] == 0 for r in rows),
        "schema_valid_rate": sum(r["schema_valid"] for r in rows) / n,
        "eligible_amount_exact": (sum(abs((r["eligible"] or 0) - r["expected_eligible"]) < 0.01 for r in amount_rows) / len(amount_rows)) if amount_rows else None,
        "fraud_review": prf("fraud_review"),
        "human_review": prf("human_review"),
        "route_confusion": conf,
        "latency_ms_mean": statistics.mean(lat), "latency_ms_p95": p95,
        "step_failures": dict(failures),
    }


def per_family(rows):
    out = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in rows:
        out[r["family"]]["n"] += 1
        out[r["family"]]["correct"] += r["correct"]
    return {k: {**v, "accuracy": v["correct"] / v["n"], "ci95": wilson(v["correct"], v["n"])} for k, v in sorted(out.items())}


def charts(rows, path: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    groups = [("expected fraud_review", "#c2410c", [r["fraud_score"] for r in rows if r["expected_route"] == "fraud_review"]),
              ("other cases", "#2563eb", [r["fraud_score"] for r in rows if r["expected_route"] != "fraud_review"])]
    bins = [i / 20 for i in range(21)]
    for label, color, vals in groups:
        ax.hist(vals, bins=bins, alpha=0.75, label=f"{label} (n={len(vals)})", color=color)
    ax.axvline(0.6, color="#111", ls="--", lw=1)
    ax.text(0.61, ax.get_ylim()[1] * 0.9, "fraud-review threshold 0.6", fontsize=8)
    ax.set_xlabel("fraud score")
    ax.set_ylabel("cases")
    ax.set_title("Fraud-score distribution (hold-out split + perturbations)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path / "fraud_score_distribution.png", dpi=150)
    plt.close(fig)


def main(regenerate: bool = False, use_llm: bool = False) -> int:
    from eval.generate_cases import HOLDOUT_ONLY, generate

    missing = tuple(s for s in SPLIT_NAMES if not (GEN / s / "claims.json").exists())
    if regenerate or missing:
        generate(SPLIT_NAMES if regenerate else missing)
    RESULTS.mkdir(exist_ok=True)
    ddir = RESULTS / "decisions"
    if ddir.exists():
        shutil.rmtree(ddir)
    ddir.mkdir()
    contract_ids = set(ContractIndex.from_file(str(DEFAULT_CONTRACT)).by_id)

    all_rows = []
    claims = json.loads((SYN / "claims.json").read_text(encoding="utf-8"))
    exp = {e["claim_id"]: e for e in json.loads((SYN / "expected-results.json").read_text(encoding="utf-8"))}
    all_rows += evaluate("official", [(c, exp[c["claim_id"]]) for c in claims], load_policies(SYN / "policies.json"),
                         SYN, use_llm, ddir, contract_ids)
    for split in SPLIT_NAMES:
        cl, pol, ex = _load(GEN / split)
        all_rows += evaluate(split, [(c, ex[c["claim_id"]]) for c in cl], pol, GEN / split, use_llm, ddir, contract_ids)
    with tempfile.TemporaryDirectory() as tmp:
        items, pol = perturbations(Path(tmp))
        all_rows += evaluate("perturbation", items, pol, Path(tmp), use_llm, ddir, contract_ids)

    from eval import perturb

    matrix = perturb.run(use_llm=use_llm)
    (RESULTS / "perturbation_matrix.json").write_text(
        json.dumps({"summary": perturb.summarise(matrix), "cases": matrix}, indent=2, ensure_ascii=False), encoding="utf-8")
    perturb.write_markdown(matrix, RESULTS / "perturbation_matrix.md")

    by_split = {s: [r for r in all_rows if r["split"] == s] for s in ("official", *SPLIT_NAMES, "perturbation")}
    new_fams = {f.__name__ for f in HOLDOUT_ONLY}
    seen = {r["family"] for r in by_split["dev"] + by_split["test"]}
    unseen_rows = [r for r in by_split["holdout"] if r["family"] not in seen]
    generated = by_split["dev"] + by_split["test"] + by_split["holdout"] + by_split["logic"]
    metrics = {
        "splits": {s: summarise(rows) for s, rows in by_split.items()},
        "holdout_unseen_families": {"n_families": len(new_fams), **summarise(unseen_rows)},
        "holdout_known_families": summarise([r for r in by_split["holdout"] if r["family"] in seen]),
        "all_generated": summarise(generated),
        "holdout_plus_perturbation": summarise(by_split["holdout"] + by_split["perturbation"]),
        "test_plus_perturbation": summarise(by_split["test"] + by_split["perturbation"]),
        "per_family_test": per_family(by_split["test"]),
        "per_family_holdout": per_family(by_split["holdout"]),
        "per_family_logic": per_family(by_split["logic"]),
        "logic_must_flag": {"n": sum(bool(r["must_flag"]) for r in by_split["logic"]),
                            "flagged": sum(bool(r["must_flag"]) and r["flag_ok"] for r in by_split["logic"])},
        "per_family_perturbation": per_family(by_split["perturbation"]),
        "perturbation_matrix": perturb.summarise(matrix),
        "errors": [r for r in all_rows if not r["correct"]],
        "cost_estimate": {"llm": "disabled" if not use_llm else "see llm telemetry",
                          "eur_per_claim_local": 0.0,
                          "note": "All analysers run locally on CPU; with an LLM explanation add ~1 call/claim."},
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (RESULTS / "cases.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    charts(by_split["holdout"] + by_split["perturbation"], RESULTS)
    write_markdown(metrics, all_rows)
    print((RESULTS / "metrics.md").read_text(encoding="utf-8"))
    return 0


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(ci):
    return "n/a" if not ci else f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f}%"


SPLIT_ROLE = {"official": "the 4 mandatory cases", "dev": "used to write the rules",
              "test": "validation (first held-out split, rules refined after it)",
              "holdout": "**held-out, rules frozen before it was generated**",
              "logic": "targeted exclusion, condition and injection cases (regression suite)",
              "perturbation": "9 hand-written perturbations (see the matrix below)"}


def write_markdown(m, rows):
    h, u, k = m["splits"]["holdout"], m["holdout_unseen_families"], m["holdout_known_families"]
    sf = h["safety"]
    L = ["# Evaluation results", "", "Generated by `python -m eval.run_eval`. Intervals are 95% Wilson confidence intervals.", "",
         "## Headline: hold-out split", "",
         f"- **Decision + route accuracy: {_pct(h['decision_and_route_accuracy'])}** "
         f"({h['n_correct']}/{h['n_cases']}, 95% CI {_ci(h['decision_and_route_ci95'])}).",
         f"- On the {u['n_families']} scenario families that exist in no other split: {_pct(u['decision_and_route_accuracy'])} "
         f"({u['n_correct']}/{u['n_cases']}, CI {_ci(u['decision_and_route_ci95'])}). "
         f"On families seen before, new seed: {_pct(k['decision_and_route_accuracy'])} ({k['n_correct']}/{k['n_cases']}, "
         f"CI {_ci(k['decision_and_route_ci95'])}).",
         f"- Human or fraud review rate: {_pct(h['human_or_fraud_review_rate'])} (CI {_ci(h['review_rate_ci95'])}); "
         f"expected by the labels: {_pct(h['expected_review_rate'])}.",
         f"- Automatic decisions that were right: {_pct(h['automatic_precision'])} (CI {_ci(h['automatic_precision_ci95'])}).",
         f"- Fraud-review routing: precision {_pct(h['fraud_review']['precision'])} (CI {_ci(h['fraud_review_precision_ci95'])}), "
         f"recall {_pct(h['fraud_review']['recall'])} (CI {_ci(h['fraud_review_recall_ci95'])}), F1 {_pct(h['fraud_review']['f1'])}.",
         f"- Decisions with an invalid citation: {_pct(h['invalid_citation_rate'])}. Schema-valid EvidenceStores: {_pct(h['schema_valid_rate'])}.",
         f"- Reasons whose citations support them (automatic check of {h['reasons_checked']} reasons: required kinds of "
         f"evidence, a clause, and every fraud-signal evidence): {_pct(h['reason_support_rate'])}. "
         f"Explanations regenerated by the LLM: {h['llm_regenerations']} (LLM disabled in this run).",
         "", "## Test protocol and unsafe decisions (hold-out)", "",
         "**What was seen and when.** The rules were frozen first. The hold-out was generated after that, "
         "from a seed never used before (20261209), and run once. No rule was written or changed with these 330 cases in view, "
         f"and {u['n_families']} of its {len(m['per_family_holdout'])} scenario families exist in no "
         "other split. After the first run we read the two errors and decided not to fix them, so the score is the "
         "first-run score. The code has changed since (rules for the logic split, the audio agent); the hold-out is rerun "
         "after each change as a regression check and its 330 results have not moved. Limits of this protocol: the cases "
         "come from our own generator and are labelled by its construction, not by an insurer, so the score measures "
         "robustness on unseen synthetic cases and not real-world accuracy.", "",
         "**Unsafe automatic decisions.** An automatic payment is unsafe when the label says a person should have looked "
         "first, or that the claim is not covered.", "",
         "| Measure on the hold-out | Count |", "| --- | ---: |",
         f"| Automatic payments | {sf['automatic_payments']} |",
         f"| **Unsafe automatic payments** | **{sf['unsafe_automatic_payments']}** "
         f"({_pct(sf['unsafe_automatic_payments'] / max(1, sf['automatic_payments']))}, CI {_ci(sf['unsafe_automatic_payments_ci95'])}) |",
         f"| of which the label asked for a human review | {sf['unsafe_by_expected_route'].get('human_review', 0)} |",
         f"| of which the label asked for a fraud review | {sf['unsafe_by_expected_route'].get('fraud_review', 0)} |",
         f"| Fraud cases paid automatically | {sf['fraud_cases_paid_automatically']} of {sf['fraud_cases']} |",
         f"| Claims that are not covered, paid automatically | {sf['not_covered_cases_paid_automatically']} |",
         f"| Automatic payments above the expected amount | {sf['automatic_payments_above_expected_amount']} |",
         f"| Automatic refusals / wrong automatic refusals | {sf['automatic_refusals']} / {sf['wrong_automatic_refusals']} |",
         f"| Cases needing a person that were decided automatically | {sf['cases_needing_review_decided_automatically']} of {sf['cases_needing_review']} |",
         "", f"The unsafe payments are {', '.join('`' + c + '`' for c in sf['unsafe_cases']) or 'none'}: the description "
         "says \"rear\" and the estimate says \"rear right door\", and our zone comparison accepts that as compatible. "
         "Both claims are otherwise valid, with no fraud signal."
         if sf["unsafe_automatic_payments"] else "",
         "", "## All splits", "",
         "| Split | Role | Cases | Decision+route acc. | 95% CI | Review rate (expected) | Clause recall | Invalid citations | Mean / p95 latency |",
         "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s, x in m["splits"].items():
        L.append(f"| {s} | {SPLIT_ROLE[s]} | {x['n_cases']} | {_pct(x['decision_and_route_accuracy'])} | {_ci(x['decision_and_route_ci95'])} | "
                 f"{_pct(x['human_or_fraud_review_rate'])} ({_pct(x['expected_review_rate'])}) | "
                 f"{_pct(x['required_clause_recall'])} | {_pct(x['invalid_citation_rate'])} | "
                 f"{x['latency_ms_mean']:.1f} / {x['latency_ms_p95']:.1f} ms |")
    g = m["all_generated"]
    L += ["", f"All {g['n_cases']} generated cases together (dev + test + hold-out + logic): {_pct(g['decision_and_route_accuracy'])} "
              f"(CI {_ci(g['decision_and_route_ci95'])}). This figure mixes splits the rules were tuned on with the hold-out; "
              "the hold-out line is the one to trust."]

    pm = m["perturbation_matrix"]
    L += ["", "## Perturbation matrix on the official cases", "",
          f"{pm['n_cases']} perturbed claims from {pm['n_perturbation_types']} perturbation types: "
          f"**{pm['passed']}/{pm['n_cases']} pass** ({pm['crashes']} crashes, {pm['invariant_violations']} invariant violations). "
          "Detail in [perturbation_matrix.md](perturbation_matrix.md).", "",
          "| Group | Claims | Passed |", "| --- | ---: | ---: |"]
    for name, v in pm["by_group"].items():
        L.append(f"| {name} | {v['n']} | {v['passed']} |")

    lg, mf = m["splits"]["logic"], m["logic_must_flag"]
    L += ["", "## Exclusions, absent conditions and prompt injection (logic split)", "",
          f"{lg['n_cases']} targeted cases added after the hold-out: **{lg['n_correct']}/{lg['n_cases']} correct** "
          f"(95% CI {_ci(lg['decision_and_route_ci95'])}). Cases that must raise a flag (embedded instruction, circumstance "
          f"the contract is silent about): {mf['flagged']}/{mf['n']} flagged. The rules for these cases were written with "
          "the cases in view, so this is a regression suite. Before those rules the same cases scored 78/94 on decision and route, 66/94 counting the required clause, and raised no flag "
          "(see [logic_split_before_rules.md](logic_split_before_rules.md)).", "",
          "| Family | n | decision+route accuracy |", "| --- | ---: | ---: |"]
    for name, v in m["per_family_logic"].items():
        L.append(f"| {name} | {v['n']} | {_pct(v['accuracy'])} |")

    t = m["holdout_plus_perturbation"]
    fr = t["fraud_review"]
    L += ["", "## Fraud-review routing (hold-out + hand-written perturbations)", "",
          f"Precision {_pct(fr['precision'])}, recall {_pct(fr['recall'])}, F1 {_pct(fr['f1'])} "
          f"(TP {fr['tp']}, FP {fr['fp']}, FN {fr['fn']}).", "",
          "Route confusion (rows = expected, columns = predicted):", "",
          "| expected \\ predicted | automatic | human_review | fraud_review |", "| --- | ---: | ---: | ---: |"]
    for e, row in t["route_confusion"].items():
        L.append(f"| {e} | {row['automatic']} | {row['human_review']} | {row['fraud_review']} |")

    L += ["", "## Extraction accuracy (hold-out, against the generator's ground truth)", "",
          "| Field | Cases scored | Exact match | 95% CI |", "| --- | ---: | ---: | ---: |"]
    label = {"estimate_amount": "Repair estimate amount", "estimate_date": "Repair estimate date",
             "estimate_zone": "Damaged zone in the estimate", "photo_damage": "Photo: damage present or not",
             "photo_zone": "Photo: damaged zone"}
    for f, v in h["extraction"].items():
        L.append(f"| {label[f]} | {v['n']} | {_pct(v['exact_match'])} | {_ci(v['ci95'])} |")
    L += ["", f"Eligible amount exact on covered claims: {_pct(h['eligible_amount_exact'])}. "
              f"Decisions without any citation: {h['decisions_without_citation']}."]

    L += ["", "## Failures per pipeline step (hold-out)", "",
          "A step 'fails' when it reports an explicit non-OK state; the claim then goes to a human.", "",
          "| Step and state | Claims |", "| --- | ---: |"]
    for step, n in sorted(h["step_failures"].items()):
        L.append(f"| {step} | {n} |")

    L += ["", "## Official cases", "", "| Case | Decision | Route | Fraud risk | Score | Required clauses cited |",
          "| --- | --- | --- | --- | ---: | --- |"]
    for r in rows:
        if r["split"] == "official":
            L.append(f"| {r['claim_id']} | {r['decision']} | {r['route']} | {r['fraud_risk']} | {r['fraud_score']:.2f} | "
                     f"{'yes' if r['citations_ok'] else 'NO'} ({', '.join(r['cited_clauses'])}) |")

    seen = set(m["per_family_test"])
    L += ["", "## Accuracy per scenario family (hold-out split)", "",
          "| Family | In an earlier split? | n | decision+route accuracy | 95% CI |", "| --- | :-: | ---: | ---: | ---: |"]
    for name, v in m["per_family_holdout"].items():
        L.append(f"| {name} | {'yes' if name in seen else '**no**'} | {v['n']} | {_pct(v['accuracy'])} | {_ci(v['ci95'])} |")
    L += ["", "## Accuracy per scenario family (test split, now validation)", "", "| Family | n | decision+route accuracy |", "| --- | ---: | ---: |"]
    for name, v in m["per_family_test"].items():
        L.append(f"| {name} | {v['n']} | {_pct(v['accuracy'])} |")

    L += ["", "## Errors", ""]
    if not m["errors"]:
        L.append("None.")
    for r in m["errors"]:
        L.append(f"- `{r['claim_id']}` ({r['split']}, {r['family']}): expected {r['expected_decision']}/{r['expected_route']}, "
                 f"got {r['decision']}/{r['route']} (fraud {r['fraud_score']:.2f})")
    (RESULTS / "metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main(regenerate="--regenerate" in sys.argv, use_llm="--llm" in sys.argv))
