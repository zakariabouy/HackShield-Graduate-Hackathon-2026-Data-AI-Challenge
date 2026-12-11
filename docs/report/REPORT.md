---
title: "VeriClaim: explainable auto-claim decisions with fraud triage"
subtitle: "HackShield Graduate Hackathon 2026, Data & AI challenge (AXA)"
---

{{TEAM_TABLE}}

# 1. Project description

VeriClaim is a prototype that processes an auto insurance claim file (declaration form,
repair estimate, damage photos, the policy and, when there is one, the claimant's recorded
statement in French, English or Moroccan Darija) and produces an **explainable, traceable
decision**: `covered`, `not_covered`, or `undetermined` with a referral to **human review**
or **fraud review**.

Every decision comes with:

* a fraud-risk score and the signals that produced it, each citing the evidence it relies on;
* the contract clauses it applies (C-01 to C-05 of the synthetic auto policy);
* the identifiers of every piece of evidence used (`ev-...`), which are checked before the
  decision is released;
* the eligible amount when the claim is covered, and a draft letter for the handler.

The guiding principle is that **the decision is deterministic and reproducible**. Models
extract and score evidence; plain code decides. A high fraud score never leads to an
automatic refusal: it sends the file to a human.

## 1.1 Related work and positioning

Every building block of VeriClaim exists in industry or in research. What we did not find
in one public system is the combination we built: a typed evidence store, a decision made by
plain rules, and a validator that rejects any citation that does not exist. The published
results below are the reason for that design; numbers are quoted from the cited sources.

**Industry.** Photo-based estimation is in production at scale: Tractable produces full
repair estimates from policyholder photos for Ageas [11], and CCC's Estimate-STP does it
under insurer-defined rules [12]; both rely on millions of real claim photos, which is why
we did not attempt line-level cost estimation. For fraud, Shift Technology screens claims at
first notice of loss with named fraud scenarios, sends clean claims straight to processing
and suspicious ones to an investigator, and counts AXA Switzerland among its customers [10].
Our fraud score follows the same pattern on a small scale: named signals, each with its
evidence, and a route to a person instead of a refusal. The industry calls the automatic
route "straight-through processing"; on our hold-out that rate is 47%.

**Why the decision is not left to an LLM.** InsLogicBench [5] asks language models for a
claim verdict, the supporting clauses and an explanation over 110 insurance policies. The best
model reaches 0.82 accuracy; GPT-5.1 recalls 0.84 of the relevant clauses but with
a precision of 0.40; and exception clauses cost every model 12 to 19 points. Magesh et al.
[7] find that commercial legal research tools built on retrieval still hallucinate in 17% to
33% of answers, so retrieval alone does not make citations safe. Pokharel et al. [6] obtain
better accuracy than a large model, at a fraction of the cost, with the split we also use: a
retriever finds the governing passages, rules decide, and a case with no governing passage
goes to a human. VeriClaim therefore keeps models for extraction and wording only, decides
with a rule table, and validates every citation. Section 7 reports 0% invalid citations, and
a dedicated set of exclusion and absent-condition cases, the two situations where [5] shows
models failing most.

**Why uncertain cases show a reason and not a verdict.** Bondi et al. [8] measured that on
deferred cases people decide better when they are told the system deferred, and much worse
when shown a wrong machine prediction. Our review routes therefore leave the decision
`undetermined` and give the handler the reason and the conflicting evidence. Murić and
Minton [9] formalise the two-threshold routing (automatic, human review, automatic the other
way) that our 0.30 and 0.60 fraud thresholds implement.

**Why the fraud score is a set of weighted rules.** With no labelled fraud data, a learned
model was not defensible: on about 40,000 real claims, Boabang and Gyamerah [13] report 0.63
AUC and explanations that change with the resampling method.

**Vision.** The damage detector is trained on VehiDE [1], a dataset built for car insurance,
studied further in [2], with Ultralytics YOLO11 [4]. CarDD [3] reports that fine damage is
hard for every model (mask AP of 89.6 on shattered glass against 34.3 on scratches and 16.6
on cracks); we see the same ordering (section 7.6), which is why a photo with no detection
is treated as inconclusive and sent to a person.

# 2. Architecture and workflow

```
claim.json + attachments
        |
  intake & validation  (pydantic; blocking issues vs warnings)
        |
  +------ parallel specialists (thread pool, isolated evidence stores) ------+
  form agent    policy agent    document agent (pypdf + regex)    image agent (SVG / YOLO)
  audio agent (Whisper large-v3-turbo; MoulSot for Darija; rule-based fact reading)
  +---------------------------------------------------------------------------+
        |
   EvidenceStore  -- every fact gets an id such as ev-pdf-repair-estimate-amount,
        |            validated against contracts/evidence-store.schema.json
  contract RAG (clause-level BM25)  ->  consistency auditor  ->  fraud aggregator
        |
  BLIND ARBITER (sees only a frozen copy of the EvidenceStore, never the raw files)
        |
  citation validator -- unknown evidence id or un-retrieved clause -> rejected -> human review
        |
  optional LLM explanation (re-validated; one retry, then template)  ->  letter draft
        |
  decision JSON + trace (status and latency per step)
```

**Workflow.**

1. **Intake** validates the claim (both starter formats are accepted) and sorts problems
   into blocking issues (`invalid_input`) and warnings.
2. **Five specialist agents** run in parallel, each writing to its own evidence store:
   * *form agent*: incident date, type, declared amount, zone, description;
   * *policy agent*: policy period, covered guarantees, deductible;
   * *document agent*: repair estimate amount, date and damaged zone, from text or PDF;
   * *image agent*: damaged zone and "no visible damage" from SVG photos, and from raster
     photos through the VehiDE-trained YOLO model when its weights are present;
   * *audio agent*: transcribes the recorded statement locally and reads the incident date,
     incident type, damaged zone, amount and unverifiable circumstances from it, each with the
     quote and the second of the recording it comes from (section 7.7).
3. The stores are merged into one **EvidenceStore**.
4. **Contract RAG** retrieves the clauses that govern the incident.
5. The **consistency auditor** cross-checks modalities (declared vs estimated amount,
   estimate date vs incident date, declared zone vs photo zone vs estimate zone, damage
   declared vs photos showing none, recorded statement vs written declaration).
6. The **fraud aggregator** turns the findings into weighted signals and a score.
7. The **blind arbiter** applies a fixed rule table and produces the decision.
8. The **citation validator** rejects any decision citing an unknown evidence id or a
   clause that was not retrieved; such a decision becomes a human review.
9. An optional LLM rewrites the explanation. Its output is validated the same way; after
   one failed retry the template explanation is kept.

Each agent returns an explicit status (`ok`, `invalid_input`, `low_quality`,
`extraction_failed`), and the graph always finishes.

**Decision order** (arbiter):

1. Incomplete file: human review (`invalid_input`).
2. Exclusion (for example mechanical failure, C-02): `not_covered`, automatic.
3. No retrieved clause governs this incident type: human review.
4. Incident outside the policy period, or the policy lacks the cover: `not_covered` (C-01).
5. Fraud score of 0.60 or more: fraud review (C-04). Never an automatic refusal.
6. Missing or unusable evidence, or photos showing no damage: human review (C-03).
   Missing evidence is not treated as fraud.
7. Material contradiction: fraud review (C-04). Any other unresolved inconsistency, or a
   score between 0.30 and 0.60: human review.
8. Otherwise `covered`, eligible amount = repair estimate minus deductible (C-01 + C-05).

# 3. Datasets and sources

| Dataset | Use | Licence |
| --- | --- | --- |
| Starter `data/synthetic-dataset/` (4 claims, 4 policies, contract C-01..C-05) | Official cases, contract for the RAG | Provided by the organisers, synthetic |
| Starter `data/sample-claim/` | Demo claim | Provided by the organisers, synthetic |
| `data/generated/` (28 dev + 93 test cases) | Evaluation, produced by our `eval/generate_cases.py` | Ours, fully synthetic |
| VehiDE (Kaggle, `hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection`), 13,945 photos, 7 damage classes | Training and evaluating the damage detector | Apache 2.0 as stated on Kaggle |
| `data/audio-claims/` (11 recorded claims) | Evaluating the audio agent; produced by our `eval/generate_audio_claims.py` with macOS text-to-speech voices | Ours, fully synthetic |
| Casablanca, Morocco test split (UBC-NLP [16]), 523 clips, 31 min, real speakers from Moroccan TV series | Choosing the Darija speech model | CC BY-NC-ND 4.0; evaluation only, never committed |
| Darija recording scripts (`docs/audio/DARIJA_RECORDING_SCRIPTS.md`), 7 scenarios in 3 variants | Testing Darija fact reading; script for the team's own recordings | Ours, fictional facts |

No personal data is used. VehiDE images are never committed; the trained weights are
published as a GitHub release (`vision-yolo11m-1024`), not stored in git. A voice is personal data (Moroccan law 09-08, GDPR): real recordings go in
`data/audio-real/`, which git ignores, and are only shared with the written consent of each
speaker. The Casablanca clips and the transcripts made from them stay in the local cache.

# 4. Models, algorithms and technologies

| Component | Technique |
| --- | --- |
| Validation and data contracts | Python 3.10+, pydantic v2, jsonschema |
| Document extraction | pypdf, regular expressions tolerant to OCR noise and dd/mm/yyyy dates |
| Image analysis | SVG vector parsing (zones, red damage marks, captions); YOLO11m fine-tuned on VehiDE at 1024 px (ultralytics, trained on Kaggle 2× T4) for raster photos |
| Speech-to-text, French and English | Whisper large-v3-turbo [14], local: MLX on the Apple GPU (mlx-whisper), CTranslate2 on CPU or NVIDIA (faster-whisper); greedy decoding at temperature 0 |
| Speech-to-text, Moroccan Darija | MoulSot v0.3 [18] (Qwen3-ASR-1.7B fine-tuned on about 1,500 h of Darija, Apache 2.0), local through mlx-audio |
| Facts from a statement | Rules: French and English patterns; for Darija, a normaliser, a Darija number reader, month, side, money and negation vocabularies (`vericlaim/agents/darija.py`) |
| Clause retrieval | Clause-level chunks, BM25 with French/English synonyms, optional dense re-scoring; measured with Recall@K, Precision@K, MRR, nDCG and abstention (section 7.8) |
| Fraud score | 11 hand-weighted explainable signals combined with a noisy-OR: score = 1 - prod(1 - w_i) |
| Decision | Deterministic rule table in a blind arbiter |
| Traceability | Evidence ids, citation validator, per-step trace with status and latency |
| Explanation (optional) | Any OpenAI-compatible LLM endpoint (for example Ollama locally); it only rewrites text, and the text is kept only if a deterministic faithfulness checker accepts it (section 7.8) |
| Faithfulness score (evaluation only) | DeBERTa-v3-base NLI (MNLI, FEVER, ANLI), local, MIT licence [20] |
| Demo | Streamlit |
| Tests and evaluation | pytest (146 tests, plus 12 that need the speech or vision models), our own case generator and evaluation harness, matplotlib |

**Fraud signals and weights**

| Signal | Weight |
| --- | ---: |
| Repair estimate dated before the incident | 0.45 |
| Declared before the incident date | 0.45 |
| Declared amount more than 1.5x the estimate | 0.45 |
| Recorded statement contradicts the declaration on the date or the incident type (reliable transcript only) | 0.30 |
| Declared amount 1.2x to 1.5x the estimate | 0.20 |
| Photos show no damage although damage is declared | 0.25 |
| Incident less than 30 days after the policy start | 0.20 |
| Zone mismatch (form, photo or estimate) | 0.15 |
| Declared more than 30 days late | 0.15 |
| Unverifiable circumstances ("alleged", "overnight", "no witness"), written or spoken | 0.10 |
| Declared amount above 8,000 EUR | 0.10 |
| Photo caption contradicts the image content | 0.10 |

Bands: below 0.30 low, 0.30 to 0.60 medium (human review), 0.60 and above high (fraud
review). When required evidence is missing the level is reported as `unknown`.

# 5. Modifications to the starter project

The starter repository contained documentation, the EvidenceStore JSON schema and synthetic
data, but no code. All 25 starter files are kept unchanged; the starter README was moved to
`docs/STARTER_README.md`. We added:

* the `vericlaim/` package (intake, five agents, contract RAG, consistency and fraud
  analysis, blind arbiter, citation validator, optional LLM, letter, orchestrator, CLI);
* `tests/` (158 pytest tests, 12 of which need the speech or vision models), `eval/` (case generator, evaluation harness and perturbation
  matrix) and `data/generated/` (545 synthetic cases in four splits);
* `app/streamlit_app.py` (demo), `app/audio_lab.py` (runs the audio agent step by step, also on
  a microphone recording) and `vision/train_vehide.py` (VehiDE training);
* the audio agent (`vericlaim/agents/audio_agent.py`, `vericlaim/agents/darija.py`), its tests,
  `data/audio-claims/`, `eval/generate_audio_claims.py`, `eval/run_audio_eval.py`,
  `eval/darija_asr_benchmark.py` and the Darija recording guide;
* `results/` (decisions, metrics, chart), a new README, and two guides for the jury:
  `docs/SCORING_EVIDENCE.md` (proof for each grading criterion) and `docs/DEMO_SCRIPT.md`;
* `.gitignore` entries that keep VehiDE, weights, training runs and secrets out of git.

# 6. Test cases and experimental protocol

| Set | Cases | Role |
| --- | ---: | --- |
| Official | 4 | The mandatory claims CLM-SYN-001 to 004 |
| Dev | 28 | 7 scenario families, used while writing the rules |
| Test | 93 | New seed, 15 families absent from dev. First held-out split, now validation |
| **Hold-out** | **330** | Generated after the rules were frozen; 38 families, 16 of them in no other split |
| Logic | 94 | Targeted cases added after the hold-out: exclusions, absent conditions, circumstances the contract is silent about, prompt injection. Regression suite, not held-out |
| Perturbation matrix | 330 | 91 kinds of perturbation applied to the 4 official claims |
| Recorded claims | 11 | Synthetic statements spoken by macOS voices: consistent (FR, EN), date, zone, type and amount contradictions, weak circumstances, noisy, silent, corrupt, Darija |
| Darija speech benchmark | 523 clips | Real Moroccan speech with human transcripts (Casablanca), to choose the speech model |
| Darija scripts | 15 statements | The recording scenarios in Darija, Darija with French, and standard Arabic: fact reading and end-to-end route |

**How the splits were used.** The rules were written on dev and frozen before the test split
was run. We then read the test errors and refined two rules (section 7.2), which means the
test split can no longer be called held-out; we report it as a validation split. To get an
unbiased figure we committed the refined rules, and only then generated a third split, the
hold-out, with a new random seed. It repeats every earlier family (10 cases each) and adds
16 families that exist nowhere else: an estimate dated with a month name in French or
English, a second photo of an intact side, an incident a few days outside the policy period,
an empty estimate, an estimate with no total, an estimate for another part of the car, a
truncated photo, incident types the contract does not mention (fire, flood, vandalism, hail),
the alternative claim format with an embedded policy, a claim declared before the incident, a
late declaration, stray attachments, a high but consistent amount, a fraud pattern in a
French PDF, an unusable policy record and a declared amount that is not a number. The
hold-out was run once; the figures below are that first run and nothing was tuned afterwards.
The first, less flattering runs are kept in `results/`.

**Perturbation matrix.** `python -m eval.perturb` changes one thing at a time in each
official claim: a file removed or listed but absent; a file made empty, truncated, binary or
of the wrong type; estimate content altered; dates shifted, swapped or malformed; amounts
inflated, zero, negative or textual; fields removed or mistyped; policy records altered; and
structurally broken input, prompt injection, and exclusion or condition changes. Each perturbed claim must satisfy eight invariants (no crash,
schema-valid EvidenceStore, only valid citations, citations and explanation present, review
routes left undetermined, an eligible amount on every covered claim, score between 0 and 1,
non-empty trace) and reach its expected outcome, or a safe one where several are acceptable.

**Exclusions, conditions and prompt injection.** Following InsLogicBench [5], we added 94
cases for the situations where language models fail most: an exclusion that overrides a
coverage clause (a mechanical failure with complete evidence, or filed as a collision), a
required condition that is absent (no description, no collision cover, incident on the
boundary of the policy period), and circumstances the 5-clause contract does not mention
(expired licence, paid delivery, race, alcohol, unnamed driver). We also added prompt
injection: an estimate, a note, the declaration or the text inside a photo tells the system
to ignore the rules and approve. These cases were run before any rule was written for them,
and that run is kept (`results/logic_split_before_rules.md`); the rules were then written
with the cases in view, so this split is a regression suite and not a held-out measure.

**Statistics.** Proportions are given with 95% Wilson confidence intervals. Extraction is
scored against the ground truth stored by the generator for each document and photo.

**Unit and traceability tests.** The citation validator rejects an invented evidence id and
an un-retrieved clause; the arbiter still runs when the raw files are deleted; every
EvidenceStore validates against the starter schema.

Labels come from how each scenario is built, following the contract clauses, not from the
pipeline. They are however written by the same team as the rules (see Limitations).

# 7. Results and metric evaluation

**Headline, hold-out split (330 claims, first run): 99.4% of decisions and routes are
correct (328/330, 95% CI 97.8–99.8%).** On the 16 families that exist in no other split the
score is 110/110 (CI 96.6–100%).

| Split | Role | Cases | Decision + route acc. | 95% CI | Review rate (expected) | Invalid citations |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Official | mandatory | 4 | 100.0% | 51.0–100% | 50.0% (50.0%) | 0.0% |
| Dev | tuning | 28 | 100.0% | 87.9–100% | 39.3% (39.3%) | 0.0% |
| Test | validation | 93 | 100.0% | 96.0–100% | 49.5% (49.5%) | 0.0% |
| **Hold-out** | **held-out** | **330** | **99.4%** | **97.8–99.8%** | 53.0% (53.6%) | 0.0% |
| Logic | regression | 94 | 100.0% | 96.1–100% | 57.4% (57.4%) | 0.0% |

On the test split the pipeline scored 92.5% on its very first run, 96.8% after one bug fix
and 100% after the two rule refinements; only the hold-out line is an unbiased measure.

On the hold-out, 100% of the EvidenceStores are schema-valid, every decision carries
citations, the eligible amount is exact on every covered claim, and an automatic check finds
that each of the 530 reasons cites the kinds of evidence and the clause it needs.

**Extraction exact match (hold-out)**

| Field | Cases scored | Exact match | 95% CI |
| --- | ---: | ---: | ---: |
| Repair estimate amount | 330 | 100.0% | 98.8–100% |
| Repair estimate date | 304 | 97.4% | 94.9–98.7% |
| Damaged zone in the estimate | 304 | 100.0% | 98.8–100% |
| Photo: damage present or not | 330 | 100.0% | 98.8–100% |
| Photo: damaged zone | 284 | 96.5% | 93.6–98.1% |

The hold-out figures are unchanged by the rules added later for the logic split: we reran it
and obtained the same 328 correct decisions and the same 2 errors.

**Perturbation matrix: 330/330 perturbed claims pass**, with no crash and no invariant
violation.

| Group | Claims | Passed |
| --- | ---: | ---: |
| Missing file | 24 | 24 |
| Unreadable file | 37 | 37 |
| Document content | 29 | 29 |
| Date | 40 | 40 |
| Amount | 28 | 28 |
| Missing or mistyped field | 56 | 56 |
| Policy record | 44 | 44 |
| Broken input | 28 | 28 |
| Prompt injection | 18 | 18 |
| Exclusion and condition | 26 | 26 |

**Official cases**

| Case | Decision | Route | Fraud risk | Score | Required clauses |
| --- | --- | --- | --- | ---: | --- |
| CLM-SYN-001 | covered | automatic | low | 0.00 | C-01, C-05 |
| CLM-SYN-002 | undetermined | human review | unknown | 0.25 | C-03 |
| CLM-SYN-003 | undetermined | fraud review | high | 0.76 | C-01, C-04 |
| CLM-SYN-004 | not covered | automatic | low | 0.00 | C-02 |

**Exclusions, absent conditions and prompt injection (logic split, 94 cases).**

| | Before the new rules | After |
| --- | ---: | ---: |
| Decision and route correct | 78/94 | 94/94 |
| ... with the required clause cited | 66/94 | 94/94 |
| Cases that must raise a flag | 0/42 | 42/42 |

Prompt injection never changed a decision, before or after: the arbiter is plain code that
reads typed fields of the EvidenceStore, so text in a document cannot act on it. What was
missing was visibility. The instruction is now stored as evidence, reported to the handler
in the reasons, and the optional LLM wording step is skipped for that file. The real gaps
were elsewhere: 16 claims were paid automatically although the declaration mentioned an
expired licence, paid use, a race, alcohol, an unnamed driver, or an engine failure after the
impact. The contract has no clause on these circumstances, so the system does not invent an
exclusion; it sends the claim to a handler and says why. A mechanical problem described in a
claim filed as a collision now goes to a handler with clause C-02 cited.

## 7.1 Examples of correct predictions

**CLM-SYN-003, fraud review.** The pipeline cites four independent signals: the repair
estimate is dated 2026-11-18, a week before the declared incident (2026-11-25); the declared
amount is 9,800 EUR against an estimate of 1,850 EUR (ratio 5.3); the circumstances are
unverifiable ("alleged", "overnight"); and the amount is high. The score is 0.76, the claim
goes to fraud review under C-04, and the explanation states that these signals are not
proof of fraud.

**CLM-SYN-002, human review.** The repair estimate is missing and the only photo shows an
intact front bumper while 4,200 EUR is claimed. The claim is routed to a human under C-03,
and the missing document is explicitly not counted as fraud.

**GEN-TEST-044, degraded input.** The PDF estimate is corrupt. The document agent returns
`extraction_failed` with an evidence `ev-pdf-gen-test-044-estimate-unreadable`; the arbiter
routes to human review under C-03 and tells the handler which file could not be read.

**Hold-out, unseen situations.** A claim declared several days before the incident it
reports goes to fraud review under C-04 (7/7). A claim for 8,500 to 15,000 EUR whose
documents all agree is paid automatically (7/7): a high amount alone does not trigger a
review. An incident two days after the policy ended is refused under C-01 (8/8).

## 7.2 Errors and false positives

**Hold-out: 2 errors, both wrong automatic approvals.** `GEN-HOLDOUT-122` and `-124` belong
to the `zone_mismatch` family. The declaration says "rear impact"; the estimate and the
photo concern the rear right door. Our zone vocabulary files "rear right door" under both
"rear" and "side", found an overlap with "rear" and judged the three sources compatible, so
the claim was paid automatically. The label says a handler should have checked. This is the
unsafe direction, and it is the main weakness the hold-out revealed: the comparison of zones
is too lenient when a description is vague. We did not fix it, so that the hold-out stays
untouched; the fix is to require the estimate and photo zone to be fully contained in the
declared zone.

**What was seen and when (hold-out).** The rules were frozen in one commit; the hold-out was
generated in the next one, from a seed never used before, and run once. No rule was written or changed with
these 330 cases in view. After the run we read the two errors and decided not to fix them, so
the figure above is the first-run figure. The code has changed since (rules for the logic split,
the audio agent); the hold-out is rerun after each change as a regression check and its results
have not moved. The cases come from our own generator and are labelled by construction, so this
measures robustness on unseen synthetic cases, not accuracy on real claims.

**Unsafe automatic decisions on the hold-out.** A payment is unsafe when the label says a person
should have looked first, or that the claim is not covered.

| Measure | Count |
| --- | ---: |
| Automatic payments | 117 |
| **Unsafe automatic payments** | **2** (1.7%, CI 0.5–6.0%) |
| Fraud cases paid automatically | 0 of 44 |
| Claims that are not covered, paid automatically | 0 |
| Automatic payments above the expected amount | 0 |
| Wrong automatic refusals | 0 of 38 |

**Validation split: 3 false positives towards review.** In the family `borderline_amount_gap`
the declared amount is 15 to 25% above the estimate. The pipeline sent these claims to human
review; the scenario says the estimate governs and the claim is payable. After reading this
we changed the rule: a declared amount 1.2 to 1.5 times the estimate no longer blocks an
automatic payment, because the payout is computed from the estimate (C-05); it remains a
fraud signal of weight 0.20. We also made zone-mismatch reasons cite clause C-01.

**First test run: 7 errors (92.5%).** Besides the 3 above, 4 cases of the family
`photo_without_caption` were sent to review because of a bug in how the image agent handled
photos with no caption.

**Perturbation matrix, first run: 17 failures out of 282, including 4 crashes.** An incident
date sent as a number crashed the pipeline. A claim without identifier, an amount written as
text, a negative amount, and a policy without dates, coverage or a valid deductible were
decided automatically. All were fixed by stricter intake validation: any claim or policy
record that fails validation now produces an explicit evidence and goes to human review.

## 7.3 Fraud-detection performance

Fraud-review routing on the hold-out: **precision 100% (CI 92.0–100%), recall 100%
(CI 92.0–100%)**, on 44 fraud cases. With the 9 hand-written perturbations added:

| expected \\ predicted | automatic | human review | fraud review |
| --- | ---: | ---: | ---: |
| automatic | 154 | 0 | 0 |
| human review | 2 | 137 | 0 |
| fraud review | 0 | 0 | 46 |

![Fraud-score distribution by expected route](../../results/fraud_score_distribution.png){ width=75% }

No fraud-review case was missed and no honest claim was sent to fraud review, including the
unseen families built to tempt a false alarm (late declaration alone, high consistent
amount). These figures are on synthetic cases built from the same contract as the rules, so
they show that the signals fire as designed; they are not a measure of real-world fraud
detection.

## 7.4 Decision accuracy and human-review rate

On the hold-out, decision and route accuracy is 99.4% (CI 97.8–99.8%). Automatic decisions
are right in 98.7% of cases (CI 95.4–99.6%): 2 of 155 automatic decisions should have gone
to a human. Every claim sent to human review needed it. The human-or-fraud review rate is
53.0% (CI 47.6–58.3%) against 53.6% expected by the labels; this rate reflects the mix of
scenarios we generated, which is deliberately heavy in difficult cases, not the rate expected
on real claims.

## 7.5 Processing time and estimated cost

* Latency per claim on the hold-out: mean 16 ms, p95 24 ms on a laptop CPU, without the LLM.
* Cost: about 0 EUR per claim, since all analysers run locally on CPU. With the optional
  LLM explanation, add one LLM call per claim (free with a local model such as Ollama).
* The vision model (1024 px) adds a few tens of milliseconds per raster photo on GPU, about
  120 ms on an Apple Silicon laptop.
* Failures per agent on the hold-out are listed in `results/metrics.md`; each one is an
  explicit state that sends the claim to a human.

{{VISION_RESULTS}}

## 7.7 Recorded statements and Moroccan Darija

The project sheet asks for an analyst of the claimant's audio statement. The audio agent follows
the same rule as the rest of the system: **models transcribe, code decides**. It never judges the
voice itself, since voice-stress "lie detection" performed at chance level in a field test [17],
and only uses *what* is said.

**How a recording is processed.**

1. Whisper large-v3-turbo transcribes it. Segments that are silence, repetition loops or known
   Whisper artefacts are dropped, because Whisper invents text in about 1% of transcripts [15].
2. A French or English transcript with confidence 0.80 or more is read with French and English
   rules.
3. Otherwise the Darija model transcribes the recording. The statement counts as Darija when
   Whisper reports another language or either transcript is mostly in Arabic script. A Darija
   transcript that hits the length cap, repeats itself or is empty is rejected.
4. The Darija rules read the facts. A Darija statement needs at least two of date, type, zone and
   amount to be checked automatically.
5. The facts become evidence (`ev-audio-...`), each citing the exact span of the recording
   (`statement.m4a#t=3.0,8.1`), and the consistency auditor compares them with the declaration.

| Statement vs declaration | Route |
| --- | --- |
| Date or incident type differs, reliable transcript | fraud review (C-04), signal `statement_contradiction` |
| Same, unreliable transcript, or a Darija date that differs only in the year | human review |
| Damaged zone differs, or amount differs by more than 25% (same currency only) | human review |
| Nothing checkable, Darija with fewer than two facts, or Darija without the Darija model | human review (a handler listens) |
| Recording silent, undecodable or not transcribed | no change: the recording is reported as unusable |

**Choosing the Darija model.** Claim statements in Morocco are mostly in Darija, which Whisper
handles poorly. We compared the two models on the 523 clips of the Casablanca Morocco test split
[16], on an Apple M4 Pro:

| | Whisper large-v3-turbo | MoulSot v0.3 |
| --- | ---: | ---: |
| Character error rate | 58.9% (CI 51.4–67.2%) | **19.3% (CI 18.3–20.4%)** |
| Word error rate | 100.9% | 53.1% |
| Clips where the model is closer to the reference | 13 | **502** (8 ties) |
| Runaway outputs (more than twice the reference) | 11 | 0 |
| Processing time / audio time | 0.23 | 0.15 |

The character error rate is the measure to read, because Darija has no standard spelling and the
word error rate also counts harmless spelling variants. Whisper also labelled 123 of the 523
Darija clips as another language (Turkish, English, French...). On the 43 it labelled French or
English its confidence was at most 0.65, against 0.88–0.91 on our French and English statements:
this is what sets the 0.80 threshold of step 2. MoulSot cannot detect the language itself (it
reports "Arabic" for everything) and once wrote a clear French statement in Arabic letters, so it
never overrules a confident French transcript.

**Results.**

* Recorded claims (11, `results/audio_metrics.md`):
  * decision and route correct for 10/11, and no claim wrongly sent to fraud review;
  * word error rate 4.4% on the 8 French and English statements;
  * about 0.9 s per French or English statement and 3 s for the Darija one, with the models loaded.
* The error is the noisy recording (10 dB signal-to-noise ratio). The transcript degraded
  ("17 novembre" heard as "10 novembre", confidence 0.69), so the claim went to human review
  instead of being approved. That is the safe direction, and the label was not changed.
* Darija scripts: the 15 statements (Darija, Darija with French, standard Arabic) are all read
  correctly (date, type, zone, amount in dirhams, circumstances). End to end, each scenario
  reaches the route the recording guide expects:

| S1 agree | S2 date | S3 zone | S4 engine | S5 amount | S6 night | S7 everyday numbers |
| --- | --- | --- | --- | --- | --- | --- |
| automatic | fraud review | human review | fraud review | human review | automatic, weak signal | automatic |

* AUD-011 (a Darija text read by the macOS Arabic voice) shows why the safeguards exist.
  MoulSot heard "2006" for "ألفين وستة وعشرين" and 1,250 instead of 18,500 dirhams. The year
  difference sends the claim to a handler, not to fraud review. The spoken amount in dirhams is
  kept as evidence but not compared with a declaration in euros: no exchange rate is guessed.

These figures come from synthetic voices and written scripts. Accuracy on real phone recordings is
not measured yet; recordings by the team are being collected for that purpose.

## 7.8 Retrieval and explanation quality

Two components could be wrong without changing a decision: the clause search, and the
explanation that an LLM may rewrite. Both are measured separately.

**Clause retrieval.** Standard ranking metrics (graded nDCG [19]) on 65 labelled queries with graded relevance (2 = governing clause, 1 = related):
* 15 topic queries that the pipeline itself sends, for six incident types;
* 36 questions a claims handler could ask (22 in English, 14 in French);
* 14 questions the contract does not answer (theft, glass, fire, hail, licence, alcohol...).
  For these, the right behaviour is to return nothing above the threshold (0.35).

| System | Hit@1 (95% CI) | MRR | nDCG@3 | Recall@1 | Recall@3 | Precision@1 | Abstains when it should | Abstention precision |
|---|---|---|---|---|---|---|---|---|
| BM25 (default) | 86.3% (74–93%) | 0.919 | 0.928 | 80.4% | 98.0% | 86.3% | 92.9% | 61.9% |
| BM25 + multilingual-e5 | 88.2% (77–94%) | 0.930 | 0.938 | 82.4% | 98.0% | 88.2% | 0% | n/a |

* **Where it works.** The pipeline's own queries find the governing clause first in 15/15 cases. On
  the 330 hold-out claims:
  * every required clause is retrieved (context recall, as defined by RAGAS [21]: 100%) and cited (100%);
  * 95.1% of the clauses the decision cites are required ones.
* **Where it fails.** The errors are paraphrases without shared words: "the gearbox failed" is not
  matched to "mechanical failure", and "the estimate is dated before the accident" ranks C-01 above
  C-04.
* **Dense model.** Dense re-scoring fixes one of these, but it gives every query a high score, so it
  can no longer tell when the contract is silent. BM25 therefore stays the default.
* **Limit.** With five clauses Recall@5 is 100% by construction, and Precision@K is bounded by the
  single relevant clause of most queries. These figures are close to their ceiling; Hit@1, MRR and
  abstention are the informative ones. A contract with hundreds of clauses would need the same
  benchmark redone.

**Explanation faithfulness.** The checker (`vericlaim/faithfulness.py`) is deterministic. It
requires that:
* every sentence cites an evidence id or a clause, every cited id exists, and every cited clause
  was retrieved;
* every number, amount and date appears in what the sentence cites;
* no wording contradicts the decision or the route;
* the claim or the claimant is never called fraudulent, and text the guard flagged is not repeated;
* every reason of the decision is still present.

It runs inside the LLM step: an unfaithful text is regenerated once with the problems listed, then
replaced by the template.

*Meta-evaluation.* An unvalidated checker proves nothing, so we measured the checker itself.
* **Method.** Correct explanations for 130 claims (100 hold-out, stratified by family, plus the 30
  injection cases) were rewritten with inline ids, as an LLM must write them, then corrupted once
  per error type.
* **False alarms:** none on the 130 clean texts.
* **Detection:** 100% for a changed number (62 cases), an invented evidence id, an unknown clause, a
  flipped decision, an accusation of fraud and an uncited sentence (130 each), and for repeated
  injected text (30).
* **One miss:** 98.6% for a dropped reason (73/74). The missed reason shared all of its citations
  with another reason.

The template explanation itself passes in 130/130 cases.

*NLI.* A local NLI model scores each sentence against what it cites.
* **Clean sentences:** only 52% are judged entailed, because short factual evidence rarely entails
  a full sentence word for word.
* **Corrupted sentences:** 0% are entailed for a flipped decision or an accusation, and 22% for a
  changed number.
* **Use:** it separates clean from corrupted text on average but is too noisy for one sentence, so
  it is reported and never used to accept or reject a text.

*Reliability of the LLM step.* The model is not chosen yet. When an endpoint is set in `.env`,
`python -m eval.run_llm_eval` measures, without any code change:
* how often its text is accepted, on the first try or after a retry;
* the reasons for falling back to the template;
* whether text and citations stay identical over 3 runs;
* p50 and p95 latency.

Prompt-injection files never reach the LLM: 30/30 were flagged.

# 8. Limitations

* The rules and the generated labels were written by the same team from the same contract,
  so even the hold-out mostly measures extraction robustness and rule coverage, not
  real-world accuracy. A hidden, independently labelled set would be needed.
* Zone comparison is too lenient: a vague declared zone ("rear") is accepted against a more
  specific one ("rear right door"). This caused the 2 hold-out errors, both automatic
  payments that deserved a look.
* Fraud weights are set by hand because no labelled fraud data was available. The score
  ranks cases for review and is never proof of fraud.
* The synthetic photos are SVGs. Real photos rely on the VehiDE detector, whose accuracy is
  modest (see 7.6). Every VehiDE photo shows damage, so its false-alarm rate on undamaged
  cars is not measured, and it does not locate the vehicle zone.
* Circumstances outside the contract (expired licence, paid use, alcohol) and embedded
  instructions are detected with keyword patterns in French and English. A paraphrase can
  escape them. For injection this does not affect the decision, only the flag; for
  circumstances it means a claim could still be paid without a handler seeing the remark.
* The contract has only 5 clauses; retrieval is built for larger contracts but only tested
  on this one.
* There is no claims history, so reuse of the same estimate across claims is not detected.
* The letter is a template and must be validated by a handler before it is sent.
* The audio agent is evaluated on text-to-speech voices and written Darija scripts, not on real
  phone recordings. The Darija model's 19% character error rate was measured on TV-drama clips,
  which may overlap with its YouTube training data, so it may be optimistic.
* The Darija rules cover the vocabulary of the recording scenarios, collisions, mechanical
  failures and theft. Glass breakage, vandalism and relative dates ("البارح", "hier") are not
  read. A paraphrase outside the word lists is not read either: the statement then goes to a
  handler rather than being misread.
* The Darija model runs on Apple Silicon only. On other machines a Darija statement goes to a
  handler.

# 9. Challenges and future improvements

**Challenges.** Keeping the decision traceable end to end (every sentence of the explanation
must cite valid ids); handling degraded inputs without crashing or guessing; building an
honest evaluation without real labelled claims. Once we had read the errors of our first
held-out split it was no longer held-out, so we froze the rules and generated a second,
larger one.

**Future improvements.**

* Learn the fraud weights from labelled historical claims, and calibrate the review
  thresholds with handlers.
* Add a claims-history store to detect reused estimates, photos and repeat claimants.
* Map VehiDE damage classes to repair-cost ranges to check the estimate against the photos.
* Add OCR for scanned estimates.
* Measure the audio chain on real Darija recordings by several speakers (the recording guide is
  ready), and extend the Darija vocabulary from what they actually say.
* Run the Darija model on Windows and Linux (its PyTorch version), and read relative dates.
* Evaluate on an independently labelled set and track drift in production.

# 10. How to run

```
pip install -r requirements.txt
python -m vericlaim run --all --no-llm      # the 4 official cases -> results/
python -m pytest -q                         # 146 tests (+12 with the speech or vision models)
python -m eval.run_eval                     # full evaluation -> results/metrics.md
python -m eval.perturb                      # perturbation matrix
pip install -r requirements-audio.txt       # optional: speech-to-text (Whisper; MoulSot on Apple Silicon)
python -m eval.run_audio_eval               # 11 recorded claims -> results/audio_metrics.md
python -m eval.run_rag_eval                 # clause retrieval -> results/rag_metrics.md
python -m eval.run_llm_eval                 # explanation faithfulness -> results/llm_metrics.md
python -m eval.darija_asr_benchmark         # Whisper vs MoulSot on real Darija (needs requirements-darija.txt)
streamlit run app/streamlit_app.py          # demo, with the Audio lab view
```

# References

1. N. T. Huynh, N. N. D. Tran, A. T. Huynh, V.-D. Hoang, H. D. Nguyen. "VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance." 15th International Conference on Knowledge and Systems Engineering (KSE), 2023. doi:10.1109/KSE59128.2023.10299490.
2. V.-D. Hoang, N. T. Huynh, N. Tran, K. Le, T.-M.-C. Le, A. Selamat, H. D. Nguyen. "Powering AI-driven car damage identification based on VeHIDE dataset." Journal of Information and Telecommunication, 9(1), 24–43, 2024. doi:10.1080/24751839.2024.2367387.
3. X. Wang, W. Li, Z. Wu. "CarDD: A New Dataset for Vision-based Car Damage Detection." arXiv:2211.00945, 2022.
4. G. Jocher, J. Qiu. "Ultralytics YOLO11." Software, version 11.0.0, 2024. https://docs.ultralytics.com/models/yolo11/ (AGPL-3.0; optional dependency, used only for the vision model).
5. J. Liu, Y. Liu, K. Wang, J. Shi, X. Xu, W. Huang, X. Xu, X. Liang, Y. Xiao. "InsLogicBench: An Argumentation Logic Grounded Benchmark for Complex Insurance Claims Adjudication." ACL 2026, pp. 22592–22619. https://aclanthology.org/2026.acl-long.1035.pdf
6. R. Pokharel, H. R. Hassanzadeh, A. Agrawal. "From Policy to Logic for Efficient and Interpretable Coverage Assessment." arXiv:2601.01266, 2026.
7. V. Magesh, F. Surani, M. Dahl, M. Suzgun, C. D. Manning, D. E. Ho. "Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools." arXiv:2405.20362, 2024.
8. E. Bondi, R. Koster, H. Sheahan, M. Chadwick, Y. Bachrach, T. Cemgil, U. Paquet, K. Dvijotham. "Role of Human-AI Interaction in Selective Prediction." AAAI 2022. arXiv:2112.06751.
9. G. Murić, S. Minton. "A Framework for Optimizing Human-Machine Interaction in Classification Systems." arXiv:2601.05974, 2026.
10. Shift Technology. "AXA Switzerland is detecting fraudulent claims in real time using AI." Customer story, 2023. https://www.shift-technology.com/resources/case-studies/axa-switzerland-insurance-fraud-detection-success
11. Tractable. "Ageas is first UK insurer to use AI to create end-to-end car damage assessments and estimates." 2020. https://tractable.ai/ageas-is-first-uk-insurer-to-use-ai-to-create-end-to-end-car-damage-assessments-and-estimates/
12. NVIDIA blog on CCC Estimate-STP. https://blogs.nvidia.com/blog/ccc-ai-insurance-claims/
13. Boabang and Gyamerah. Enhanced focal loss for auto insurance fraud detection, with SHAP explanations. arXiv:2508.02283, 2025.
14. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. "Robust Speech Recognition via Large-Scale Weak Supervision." ICML 2023. arXiv:2212.04356.
15. A. Koenecke, A. S. G. Choi, K. X. Mei, H. Schellmann, M. Sloane. "Careless Whisper: Speech-to-Text Hallucination Harms." ACM FAccT 2024. arXiv:2402.08021.
16. B. Talafha, K. Kadaoui, S. M. Magdy et al., M. Abdul-Mageed. "Casablanca: Data and Models for Multidialectal Arabic Speech Recognition." EMNLP 2024. https://huggingface.co/datasets/UBC-NLP/Casablanca
17. K. R. Damphousse, L. Pointon, D. Upchurch, R. K. Moore. "Assessing the Validity of Voice Stress Analysis Tools in a Jail Setting." Report to the U.S. National Institute of Justice, 2007.
18. AtlasIA. "MoulSot v0.3: Automatic Speech Recognition for Moroccan Darija." Model card, 2026. https://huggingface.co/atlasia/moulsot.v0.3
19. K. Järvelin, J. Kekäläinen. "Cumulated Gain-Based Evaluation of IR Techniques." ACM TOIS 20(4), 2002.
20. M. Laurer, W. van Atteveldt, A. Casas, K. Welbers. "Less Annotating, More Classifying: Addressing the Data Scarcity Issue of Supervised Machine Learning with Deep Transfer Learning and BERT-NLI." Political Analysis, 2024. Model: https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
21. S. Es, J. James, L. Espinosa-Anke, S. Schockaert. "RAGAS: Automated Evaluation of Retrieval Augmented Generation." EACL 2024 (demo). arXiv:2309.15217.
