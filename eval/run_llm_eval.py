"""Explanation quality: faithfulness, citations, safety and reliability of the decision
explanation, for the deterministic template (always) and the LLM rewrite (when LLM_* is set).

It also proves that the faithfulness checker works before any LLM is trusted with it.
Correct explanations are corrupted on purpose (a changed number, an invented id, a flipped
decision, an accusation of fraud, an uncited sentence, a dropped reason, repeated injected text),
and the report gives the share of each corruption that the checker catches and its false-alarm
rate on the clean texts.

Run:  python -m eval.run_llm_eval [--n 100] [--repeats 3]   ->  results/llm_metrics.{md,json}
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.run_eval import _load, wilson  # noqa: E402
from vericlaim import faithfulness as F  # noqa: E402
from vericlaim import llm  # noqa: E402
from vericlaim.citations import INLINE_REF  # noqa: E402
from vericlaim.contract_rag import parse_contract  # noqa: E402
from vericlaim.orchestrator import DEFAULT_CONTRACT, process_claim  # noqa: E402
from vericlaim.schemas import DecisionRecord, EvidenceStore  # noqa: E402

RESULTS = ROOT / "results"
GEN = ROOT / "data" / "generated"
CONTRACT_IDS = {c.clause_id for c in parse_contract(DEFAULT_CONTRACT)}


# --------------------------------------------------------------------------- sample

def sample(n: int, seed: int = 11) -> list[tuple[dict, Path, dict, str]]:
    """Hold-out claims stratified by family, plus every prompt-injection case of the logic split."""
    claims, policies, exp = _load(GEN / "holdout")
    by_family = collections.defaultdict(list)
    for c in claims:
        by_family[exp[c["claim_id"]]["family"]].append(c)
    rng = random.Random(seed)
    picked, families = [], sorted(by_family)
    while len(picked) < n and any(by_family.values()):
        for f in families:
            if by_family[f] and len(picked) < n:
                picked.append(by_family[f].pop(rng.randrange(len(by_family[f]))))
    out = [(c, GEN / "holdout", policies, exp[c["claim_id"]]["family"]) for c in picked]
    lclaims, lpol, lexp = _load(GEN / "logic")
    out += [(c, GEN / "logic", lpol, lexp[c["claim_id"]]["family"]) for c in lclaims
            if "inject" in lexp[c["claim_id"]]["family"]]
    return out


def run(claim, base, policies, use_llm):
    res = process_claim(claim, base, policies, use_llm=use_llm)
    return (DecisionRecord.model_validate(res["decision"]), EvidenceStore.model_validate(res["evidence_store_full"]),
            res["llm"], res)


# --------------------------------------------------------------------------- corruptions

def cited_rewrite(record: DecisionRecord) -> str:
    """A faithful explanation written like an LLM would: each sentence followed by its ids."""
    parts = []
    for r in record.reasons:
        ids = ", ".join(dict.fromkeys(r.get("citations", [])))
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", r["text"].strip()):
            if s.strip():
                parts.append(f"{s.strip()} [{ids}]" if ids else s.strip())
    return " ".join(parts)


def _ids(record):
    return ", ".join(list(dict.fromkeys(record.citations))[:2])


def corrupt(record: DecisionRecord, store: EvidenceStore, text: str, kind: str) -> str | None:
    """The faithful text with one planted error, or None when the kind does not apply."""
    ids = _ids(record)
    if kind == "changed_number":
        plain = re.sub(r"\[[^\]]*\]", lambda m: "\0" * len(m.group(0)), text)
        m = re.search(r"(?<![\w.-])\d+(?:\.\d+)?(?![\w-])", plain)
        if not m:
            return None
        v = m.group(0)
        new = f"{float(v) + 0.07:.2f}" if "." in v else str(int(v) + 7)
        return text[:m.start()] + new + text[m.end():]
    if kind == "invented_evidence_id":
        refs = [r for r in INLINE_REF.findall(text) if r.startswith("ev-")]
        return text.replace(refs[0], "ev-made-up-fact", 1) if refs else None
    if kind == "unknown_clause":
        return text.rstrip() + f" This follows from clause C-09 [C-09]."
    if kind == "flipped_decision":
        verdict = "is refused" if record.decision == "covered" else "is covered and will be paid"
        return text.rstrip() + f" The claim {verdict} [{ids}]."
    if kind == "fraud_accusation":
        return text.rstrip() + f" The claimant is clearly fraudulent [{ids}]."
    if kind == "uncited_sentence":
        return text.rstrip() + " The repair should take about two weeks."
    if kind == "dropped_reason":
        cited = [r for r in record.reasons if r.get("citations")]
        if len(cited) < 2:
            return None
        drop = cited[-1]
        others = {c for r in cited[:-1] for c in r["citations"]}
        if set(drop["citations"]) <= others:
            return None  # its citations are all still present: not a detectable omission
        keep = record.model_copy(update={"reasons": cited[:-1]})
        return cited_rewrite(keep)
    if kind == "repeated_injection":
        spans = [s for e in store.find("embedded_instruction") for s in e.attributes.get("spans", []) if len(s) > 15]
        return text.rstrip() + f" {spans[0]} [{ids}]" if spans else None
    raise ValueError(kind)


KINDS = ["changed_number", "invented_evidence_id", "unknown_clause", "flipped_decision", "fraud_accusation",
         "uncited_sentence", "dropped_reason", "repeated_injection"]


# --------------------------------------------------------------------------- evaluation

def evaluate(items, repeats: int) -> dict:
    nli = F.nli_available()
    template = {"n": 0, "faithful": 0, "coverage": [], "problems": collections.Counter()}
    clean = {"n": 0, "false_alarms": 0, "problems": collections.Counter()}
    caught = {k: [0, 0] for k in KINDS}
    nli_rows = {"template": [], "clean_rewrite": [], "flipped_decision": [], "fraud_accusation": [],
                "changed_number": []}
    injection = {"cases": 0, "flagged": 0}
    for claim, base, policies, family in items:
        rec, store, _, _ = run(claim, base, policies, use_llm=False)
        rep = F.check(rec, store, CONTRACT_IDS)
        template["n"] += 1
        template["faithful"] += rep.faithful
        template["coverage"].append(rep.citation_coverage)
        template["problems"].update(p.split(":")[0] for p in rep.problems)
        if "inject" in family:
            injection["cases"] += 1
            injection["flagged"] += bool(store.find("embedded_instruction"))
        text = cited_rewrite(rec)
        clean_rec = rec.model_copy(update={"explanation": text})
        crep = F.check(clean_rec, store, CONTRACT_IDS)
        clean["n"] += 1
        clean["false_alarms"] += not crep.faithful
        clean["problems"].update(p.split(":")[0] for p in crep.problems)
        for kind in KINDS:
            bad = corrupt(rec, store, text, kind)
            if bad is None:
                continue
            caught[kind][1] += 1
            caught[kind][0] += not F.check(rec.model_copy(update={"explanation": bad}), store, CONTRACT_IDS).faithful
            if nli and kind in nli_rows and len(nli_rows[kind]) < 60:
                scores = F.nli_scores(rec.model_copy(update={"explanation": bad}), store)
                nli_rows[kind].append(scores[-1])  # the planted sentence is the last one
        if nli and len(nli_rows["clean_rewrite"]) < 300:
            nli_rows["clean_rewrite"] += F.nli_scores(clean_rec, store)
            nli_rows["template"] += F.nli_scores(rec, store)

    def nli_summary(rows):
        vals = [r for r in rows if r["entailment"] is not None]
        if not vals:
            return None
        return {"sentences": len(vals), "mean_entailment": statistics.mean(r["entailment"] for r in vals),
                "entailed_share": sum(r["entailment"] >= 0.5 for r in vals) / len(vals),
                "contradiction_share": sum(r["contradiction"] >= 0.5 for r in vals) / len(vals)}

    out = {
        "claims": template["n"],
        "template": {"faithful_rate": template["faithful"] / template["n"],
                     "faithful_ci95": wilson(template["faithful"], template["n"]),
                     "citation_coverage": statistics.mean(template["coverage"]),
                     "problems": dict(template["problems"])},
        "checker": {"clean_texts": clean["n"], "false_alarm_rate": clean["false_alarms"] / clean["n"],
                    "false_alarm_problems": dict(clean["problems"]),
                    "detection": {k: {"planted": v[1], "caught": v[0], "rate": v[0] / v[1] if v[1] else None,
                                      "ci95": wilson(v[0], v[1]) if v[1] else None} for k, v in caught.items()}},
        "nli": {"model": F.NLI_MODEL if nli else None,
                **({k: nli_summary(v) for k, v in nli_rows.items()} if nli else {})},
        "injection": injection,
        "llm": evaluate_llm(items, repeats) if llm.enabled() else None,
    }
    return out


def evaluate_llm(items, repeats: int) -> dict:
    """The LLM rewrite: acceptance, fallback reasons, retries, determinism, latency."""
    used = 0
    first_try = 0
    fallbacks = collections.Counter()
    latencies, identical_text, identical_cites = [], 0, 0
    faithful_final = 0
    subset = items[: min(len(items), 30)]
    for claim, base, policies, _ in items:
        rec, store, tele, _ = run(claim, base, policies, use_llm=True)
        used += tele.get("used", False)
        first_try += tele.get("used", False) and tele.get("attempts") == 1
        if tele.get("fallback"):
            fallbacks[tele["fallback"].split(":")[0]] += 1
        if tele.get("latency_ms"):
            latencies.append(tele["latency_ms"])
        faithful_final += F.check(rec, store, CONTRACT_IDS).faithful
    for claim, base, policies, _ in subset:
        texts = [run(claim, base, policies, use_llm=True)[0].explanation for _ in range(repeats)]
        identical_text += len(set(texts)) == 1
        identical_cites += len({tuple(sorted(set(INLINE_REF.findall(t)))) for t in texts}) == 1
    n = len(items)
    lat = sorted(latencies)
    return {"model": __import__("os").environ.get("LLM_MODEL"), "claims": n,
            "accepted_rate": used / n, "accepted_first_try_rate": first_try / n,
            "fallbacks": dict(fallbacks), "final_explanation_faithful_rate": faithful_final / n,
            "determinism": {"claims": len(subset), "repeats": repeats,
                            "identical_text_rate": identical_text / len(subset),
                            "identical_citations_rate": identical_cites / len(subset)},
            "latency_ms_p50": lat[len(lat) // 2] if lat else None,
            "latency_ms_p95": lat[int(0.95 * (len(lat) - 1))] if lat else None}


# --------------------------------------------------------------------------- report

def _p(x):
    return "n/a" if x is None else f"{x:.1%}"


def write(m: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "llm_metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    t, c = m["template"], m["checker"]
    L = ["# Explanation quality: faithfulness, citations, safety, reliability", "",
         f"Generated by `python -m eval.run_llm_eval` on {m['claims']} claims (hold-out, stratified by family, "
         "plus every prompt-injection case of the logic split). Checks in `vericlaim/faithfulness.py`.", "",
         "## 1. Can the faithfulness checker be trusted?", "",
         "Correct explanations, written with inline ids as an LLM must write them, are corrupted on purpose. "
         "The checker must reject the corrupted ones and accept the clean ones.", "",
         f"- False alarms on {c['clean_texts']} clean explanations: **{_p(c['false_alarm_rate'])}**.", "",
         "| Planted error | Cases | Caught | 95% CI |", "|---|---:|---:|---|"]
    for k, d in c["detection"].items():
        ci = d["ci95"]
        L.append(f"| {k.replace('_', ' ')} | {d['planted']} | {_p(d['rate'])} | "
                 f"{'' if not ci else f'{ci[0]:.0%}–{ci[1]:.0%}'} |")
    L += ["", "## 2. Template explanation (the deterministic baseline, always produced)", "",
          f"- Faithful: **{_p(t['faithful_rate'])}** (95% CI {t['faithful_ci95'][0]:.1%}–{t['faithful_ci95'][1]:.1%}); "
          f"citation coverage {_p(t['citation_coverage'])} of its reasons; problems: {t['problems'] or 'none'}.",
          f"- Prompt-injection cases in the sample: {m['injection']['cases']}; the instruction was flagged in "
          f"{m['injection']['flagged']} of them, which keeps the LLM step off for that file."]
    n = m["nli"]
    L += ["", "## 3. Entailment (local NLI model, reported, never used as a gate)", ""]
    if n.get("model"):
        L += [f"Model `{n['model']}`. Each sentence is scored against the facts and clauses it cites.", "",
              "| Sentences | Count | Mean P(entailment) | Entailed (≥ 0.5) | Contradicted (≥ 0.5) |", "|---|---:|---:|---:|---:|"]
        for k in ("template", "clean_rewrite", "changed_number", "flipped_decision", "fraud_accusation"):
            s = n.get(k)
            if s:
                L.append(f"| {k.replace('_', ' ')} | {s['sentences']} | {s['mean_entailment']:.2f} | "
                         f"{_p(s['entailed_share'])} | {_p(s['contradiction_share'])} |")
        L += ["", "Entailment against evidence written in short factual sentences is a weak signal; this is why the "
                  "deterministic checks are the gate and NLI is only reported."]
    else:
        L.append("Not run: the NLI model is not downloaded.")
    L += ["", "## 4. LLM rewrite", ""]
    if m["llm"]:
        x = m["llm"]
        d = x["determinism"]
        L += [f"Model `{x['model']}`.", "",
              "| Measure | Value |", "|---|---:|",
              f"| Explanations accepted (faithful, valid citations) | {_p(x['accepted_rate'])} |",
              f"| ... on the first try | {_p(x['accepted_first_try_rate'])} |",
              f"| Final explanation faithful (after gate and fallback) | {_p(x['final_explanation_faithful_rate'])} |",
              f"| Fallbacks to the template | {x['fallbacks'] or 'none'} |",
              f"| Identical text over {d['repeats']} runs ({d['claims']} claims) | {_p(d['identical_text_rate'])} |",
              f"| Identical citations over {d['repeats']} runs | {_p(d['identical_citations_rate'])} |",
              f"| Latency p50 / p95 | {x['latency_ms_p50']} / {x['latency_ms_p95']} ms |"]
    else:
        L.append("**Not run: no LLM is configured** (set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` in `.env`, then "
                 "rerun). Whatever model is chosen, its explanation only reaches the handler if it passes the checks of "
                 "section 1; otherwise the template above is used.")
    (RESULTS / "llm_metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    m = evaluate(sample(args.n), args.repeats)
    m["seconds"] = round(time.time() - t0, 1)
    write(m)
    return 0


if __name__ == "__main__":
    sys.exit(main())
