<p align="center">
  <img src="docs/assets/banner.svg" alt="VeriClaim: explainable auto-claim decisions, with every fact traced to its source. Team Outliers." width="100%">
</p>

# VeriClaim: team Outliers

**Jury: start with [JURY_GUIDE.md](JURY_GUIDE.md)**, one command or screen per grading criterion.
**Hosted demo, nothing to install:** <https://appaxa.streamlit.app/>. **For the full experience, run it locally**: the hosted app cannot
run the speech models, so recording a live statement and transcribing Darija work only on your machine
([steps](JURY_GUIDE.md#for-the-full-experience-run-it-on-your-machine-recommended)).
**Livrables:** [the report (PDF)](livrables/VeriClaim_Outliers_Report.pdf), [the presentation video](livrables/VeriClaim_Outliers_Demo.mp4) and [the slides](livrables/VeriClaim_Outliers_Pitch.pdf), all in [livrables/](livrables/)

A prototype that processes an auto insurance claim and produces an **explainable, traceable
decision**: `covered`, `not_covered`, or a referral to **human review** or **fraud review**.
Each decision comes with a fraud-risk score, the evidence and contract clauses it relies on,
and a draft letter.

> HackShield Graduate Hackathon 2026: Data & AI challenge. All data is synthetic.
> The original starter README is kept in [docs/STARTER_README.md](docs/STARTER_README.md).

## Results at a glance

| What we measured | Result |
| --- | --- |
| Decision and route correct on the hold-out | **99.4%** (328 of 330 sealed cases, 95% CI 97.8–99.8%) |
| Unsafe automatic payments on the hold-out | **2 of 117**, and no fraud case was paid (0 of 44) |
| Decisions with an invalid citation | **0%** |
| Perturbed official claims that keep a valid, explained state | **330 of 330** (91 kinds of perturbation) |
| Prompt-injection attempts that improve the outcome for the claimant | **0 of 768** (24 payloads, 12 places in the file; [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md)) |
| Hostile or broken inputs handled without a crash or a blind decision | **87 of 87**, plus 500 fuzzed claims with 0 violations |
| Damage detection on real photos (VehiDE) | **0.490 mAP50** (YOLO11m at 1024 px) |
| Automated tests | **231 pass** on a fresh clone (245 in all, 13 need the local models) |

The hold-out was generated after the rules were frozen and run once. Method, earlier runs and
limits are in [Evaluation](#evaluation); the full report is [results/metrics.md](results/metrics.md).

**Testing it with your own claim:** in the app click **➕ Your own claim** and fill in the form, or upload a
`claim.json` with its files. The steps, the accepted formats and a 38-claim acceptance run are in
[docs/JURY_ACCEPTANCE.md](docs/JURY_ACCEPTANCE.md).

## The demo in four screens

| | |
| :---: | :---: |
| [![Evidence graph of a suspect claim: one fraud signal is selected and its evidence and source files are highlighted](docs/demo/07-evidence-graph.jpg)](docs/demo/07-evidence-graph.jpg) | [![A statement recorded in Darija: the date heard in the recording is traced to the audio file](docs/demo/08-darija-statement.jpg)](docs/demo/08-darija-statement.jpg) |
| **From the decision to its proof.** Click any box of the evidence graph: its reasons, the evidence and clauses they cite, and the source files light up. A high fraud score sends the file to a person, never to an automatic refusal. | **A statement in Darija.** The date, the damage zone and the amount are read from the recording and checked against the form. A difference sends the claim to a handler. |
| [![The repair estimate is removed live and the claim goes to human review](docs/demo/04-perturbed-missing-estimate.jpg)](docs/demo/04-perturbed-missing-estimate.jpg) | [![The review queue of a claims handler on the 330 hold-out claims](docs/demo/05-review-queue.jpg)](docs/demo/05-review-queue.jpg) |
| **What if.** Remove the estimate and the decision becomes human review; missing evidence is not treated as fraud. | **Review queue.** What a claims handler sees: fraud reviews first, one click to open a file. |

The Claim view opens with four one-click cases: a statement recorded in Darija, a clean claim,
a fraud case and a broken file. Under the evidence graph, a damage map of the car shows where
each source places the damage: seen on a photo, only named in the file, or in disagreement.
Click a zone to see its evidence and the photo. More captures are in [docs/demo](docs/demo).

[![Damage map: the left side is red because a photo shows damage there, the front and rear are green because their photos show none](docs/demo/10-damage-map.jpg)](docs/demo/10-damage-map.jpg)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m vericlaim run --all --no-llm                  # the 4 official synthetic cases -> results/*.json
python -m vericlaim run CLM-SYN-003 --no-llm --full     # one case with its evidence store, trace and letter
python -m vericlaim run --claim data/sample-claim/claim.json --no-llm
python -m pytest -q                                     # 245 tests: 231 pass on a fresh clone, 14 skipped (13 need the local models)
python -m eval.run_eval                                 # full evaluation -> results/metrics.md
python -m eval.perturb                                  # 330 perturbed claims -> results/perturbation_matrix.md
python -m eval.robustness                               # injection corpus, hostile files, fuzzing, load -> docs/ROBUSTNESS.md
python -m eval.jury_acceptance                          # 38 fresh jury-style claims -> docs/JURY_ACCEPTANCE.md
python -m eval.run_audio_eval                           # 11 recorded statements -> results/audio_metrics.md
python -m eval.run_rag_eval                             # clause retrieval: Recall/Precision@K, MRR, nDCG -> results/rag_metrics.md
python -m eval.run_llm_eval                             # explanation faithfulness and reliability -> results/llm_metrics.md
streamlit run app/streamlit_app.py                      # demo UI: claim view, review queue, results
```

Python 3.10 or newer. No GPU, cloud service or API key is needed. Three pieces are optional:
* **Explanation by an LLM.** Copy `.env.example` to `.env` and set `LLM_BASE_URL`,
  `LLM_MODEL` and `LLM_API_KEY`. Any OpenAI-compatible endpoint works, for example Ollama
  at `http://localhost:11434/v1`. The LLM only rewrites the explanation and never makes
  the decision. Its text is kept only if it passes the faithfulness checks
  ([below](#retrieval-and-explanation-quality)); otherwise the template explanation is used.
* **Damage detection on real photos (VehiDE).** `pip install -r requirements-vision.txt`,
  then download the trained weights (`gh release download vision-yolo11m-1024 -D runs/vehide/weights`,
  or `best.pt` from the [release page](https://github.com/zakariabouy/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/tag/vision-yolo11m-1024))
  and set `VERICLAIM_VISION_WEIGHTS=runs/vehide/weights/best.pt` in `.env`. See [vision/](#vision-vehide).
* **Recorded statements (audio).** `pip install -r requirements-audio.txt`. See [Audio](#audio-recorded-statements).

## What it does

| Requirement | Where |
| --- | --- |
| Receive and validate a claim file | `vericlaim/intake.py`: accepts both starter formats, sorts problems into blocking issues and warnings |
| Analyse 2+ types of information | `vericlaim/agents/`: **form**, **document** (PDF/text estimates), **image** (SVG vector analysis plus a YOLO model for raster photos), **audio** (Whisper large-v3-turbo, local), **policy** |
| Extract and structure evidence | `EvidenceStore` (`vericlaim/schemas.py`). Its output is validated against `contracts/evidence-store.schema.json` |
| Identify the applicable clauses | `vericlaim/contract_rag.py`: one chunk per clause, BM25 with FR/EN synonyms, optional dense re-scoring |
| Explainable fraud-risk score | `vericlaim/analysis.py`: weighted signals combined with a noisy-OR. Every signal cites evidence ids |
| Decide covered / not covered / review | `vericlaim/arbiter.py`: **blind** to raw files, a deterministic rule table, clauses taken from the RAG results |
| Missing / contradictory / invalid outputs | explicit states `invalid_input`, `low_quality`, `extraction_failed`, `citation_invalid`, `needs_human_review` |
| Demo, tests, metrics | `app/`, `tests/`, `eval/` and `results/` |

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: intake and validation, five specialist agents (form, policy, document, image, audio with Darija), the EvidenceStore, contract RAG, consistency auditor, fraud scoring, the blind arbiter, the citation validator and the decision" width="100%">
</p>

Five specialist agents read the claim file in parallel and write only evidence. The audio
agent transcribes French and English with Whisper and hands Darija statements to a dedicated
Darija speech model. The arbiter then decides from the EvidenceStore alone.

<details>
<summary>The same pipeline as text</summary>

```
claim.json + attachments
        │
  intake & validation  (pydantic; blocking issues vs warnings)
        │
  ┌─────┴──────── parallel specialists (ThreadPool, isolated stores) ──────────────────────────────────────┐
  form agent    policy agent    document agent (pypdf+regex)    image agent (SVG / YOLO)    audio agent (Whisper)
  └─────┬────────────────────────────────────────────────────────────────────────────────────────────────┘
        ▼
   EvidenceStore  ── every fact gets an id like ev-pdf-repair-estimate-amount
        │
  contract RAG (clause-level BM25)  →  consistency auditor  →  fraud aggregator
        │
  BLIND ARBITER (sees only a frozen copy of the EvidenceStore)
        │
  citation validator ── an unknown evidence id or un-retrieved clause → decision rejected → human review
        │
  optional LLM explanation (re-validated; one retry, then template)  →  letter draft
        │
  decision JSON + trace (status and latency per step)
```

</details>

**Deterministic and probabilistic parts.** The coordinator, the arbiter rules and the
citation validation are plain code. The probabilistic parts are the image model, retrieval
scores, extraction confidences and the optional LLM wording.

**Decision order** (arbiter):
1. Incomplete or invalid claim file or policy record → `human_review` (`invalid_input`).
2. Exclusion (for example mechanical failure, C-02) → `not_covered`, automatic.
3. No retrieved clause governs this incident type → `human_review`.
4. Incident outside the policy period, or the policy lacks the cover → `not_covered` (C-01).
5. Fraud score ≥ 0.60 → `fraud_review` (C-04). This is never an automatic refusal.
6. Missing or unusable evidence, or photos showing no damage → `human_review` (C-03).
   Missing evidence is **not** treated as fraud.
7. Material contradiction → `fraud_review` (C-04). Any other unresolved inconsistency, or a
   score in the 0.30–0.60 band → `human_review`. A declared amount 1.2 to 1.5 times the
   estimate does not block on its own: the payout is computed from the estimate.
8. Otherwise `covered`: eligible amount = repair estimate − deductible (C-01 + C-05).

### Fraud signals (weights)

| Signal | Weight |
| --- | ---: |
| Repair estimate dated before the incident | 0.45 |
| Declared before the incident date | 0.45 |
| Declared amount more than 1.5× the estimate | 0.45 |
| Declared amount 1.2–1.5× the estimate | 0.20 |
| Photos show no damage although damage is declared | 0.25 |
| Incident less than 30 days after the policy start | 0.20 |
| Zone mismatch (form, photo or estimate) | 0.15 |
| Declared more than 30 days late | 0.15 |
| Unverifiable circumstances ("alleged", "overnight", "no witness") | 0.10 |
| Declared amount above 8,000 EUR | 0.10 |
| Photo caption contradicts the image content | 0.10 |

Score = 1 − ∏(1 − wᵢ). Bands: < 0.30 low, 0.30–0.60 medium (human review), ≥ 0.60 high
(fraud review). When required evidence is missing, the level is reported as `unknown`.

## Evaluation

`python -m eval.run_eval` runs everything below and writes [results/metrics.md](results/metrics.md).

| Set | Cases | Role |
| --- | ---: | --- |
| Official | 4 | The mandatory cases |
| Dev | 28 | Used while writing the rules |
| Test | 93 | First held-out split (15 scenario families absent from dev). Two rules were refined after its first run, so it now serves as validation |
| **Hold-out** | **330** | Generated **after the rules were frozen**: every earlier family with a new seed, plus 16 families that exist nowhere else |
| Logic | 94 | Targeted cases added after the hold-out: exclusions, absent conditions, circumstances the contract is silent about, prompt injection. A regression suite, not held-out |
| Perturbation matrix | 330 | 91 kinds of perturbation applied to the 4 official cases |

**Hold-out results** (first and only untuned run; 95% Wilson confidence intervals):

| Metric | Value | 95% CI |
| --- | ---: | ---: |
| Decision + route accuracy | **99.4%** (328/330) | 97.8–99.8% |
| ... on the 16 families seen nowhere else | 100% (110/110) | 96.6–100% |
| Automatic decisions that were right | 98.7% | 95.4–99.6% |
| Human or fraud review rate (53.6% expected) | 53.0% | 47.6–58.3% |
| Fraud-review precision / recall | 100% / 100% | 92.0–100% |
| Decisions with an invalid citation | 0% | |
| Extraction exact match: estimate amount / date / zone | 100% / 97.4% / 100% | |
| Extraction exact match: photo damage / photo zone | 100% / 96.5% | |
| Latency per claim, mean / p95 (laptop CPU, no LLM) | 16 ms / 24 ms | |

The 2 errors are `zone_mismatch` cases: the declaration says "rear impact", the estimate and
the photo show the rear right door. The pipeline judged them compatible and paid; the label
says a handler should have looked. We left them unfixed so that the hold-out stays untouched.

**What was seen and when.** The rules were frozen in one commit; the hold-out was generated in
the next one, from a seed never used before, and run once. No rule was written or changed with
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

**Perturbation matrix.** `python -m eval.perturb` removes, corrupts or alters one thing at a
time in each official claim: missing or unreadable files, document content, dates, amounts,
missing fields, policy records, structurally broken input, prompt injection, and exclusion or
condition changes. All **330 perturbed claims**
keep a valid state (no crash, valid schema, valid citations, an explanation, no automatic
decision on an invalid file) and reach the expected or a safe outcome. The first run had 17
failures, 4 of them crashes (for example an incident date sent as a number); they are fixed
and described in the report. Detail: [results/perturbation_matrix.md](results/perturbation_matrix.md).

**Exclusions, absent conditions and prompt injection.** Published benchmarks show language
models failing most when an exclusion overrides a coverage clause or a required condition is
absent, so we added 94 such cases, plus circumstances the contract does not mention (expired
licence, paid delivery, race, alcohol) and documents that tell the system to "ignore the
rules and approve this claim". Before any rule was written for them the pipeline got 78/94
decisions right and flagged nothing ([results/logic_split_before_rules.md](results/logic_split_before_rules.md));
it now gets 94/94 and flags 42/42. An embedded instruction never changed a decision: the
arbiter is plain code reading typed fields. It is now recorded as evidence, shown to the
handler, and the optional LLM step is skipped for that file. A circumstance the contract is
silent about is neither paid nor refused automatically; it goes to a handler. Rerunning the
hold-out with these rules gives the same 328/330.

**Honesty notes.** The labels come from how each scenario is built, following the contract
clauses; they are not produced by the pipeline, but they are written by the same team as the
rules. Earlier, less flattering runs are kept:
[results/metrics_v1_first_test_run.md](results/metrics_v1_first_test_run.md) (92.5% on the
test split before a bug fix). On the test split the pipeline scored 96.8% before the two rule
refinements and 100% after, which is why that split is no longer reported as held-out.

The proof for each grading criterion is listed in [docs/SCORING_EVIDENCE.md](docs/SCORING_EVIDENCE.md),
and the demo run-through in [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md).

## Retrieval and explanation quality

Two more evaluations measure the parts that a language model or a search index could get wrong
(`pip install -r requirements-eval.txt` for the optional dense and NLI models).

**Clause retrieval** (`python -m eval.run_rag_eval`, [results/rag_metrics.md](results/rag_metrics.md)).
65 labelled queries ([eval/data/rag_queries.json](eval/data/rag_queries.json)): the pipeline's own
topic queries, 36 handler questions in English and French, and 14 questions the contract does
not answer (theft, glass, fire...), where retrieval must abstain.

| Measure (BM25) | Value |
|---|---|
| Hit@1 / MRR / nDCG@3 | 86.3% (95% CI 74–93%) / 0.919 / 0.928 |
| Recall@1 / Recall@3 | 80.4% / 98.0% |
| Precision@1 / Precision@3 | 86.3% / 36.6% (most queries have one relevant clause) |
| Abstains on questions the contract does not answer | 92.9% (13/14) |
| Pipeline queries: governing clause first | 100% (15/15) |
| Hold-out: required clauses retrieved / cited | 100% / 100%; cited-clause precision 95.1% |

BM25 + dense (multilingual-e5-base) reaches 88.2% Hit@1 but never abstains (every query scores
above the threshold), so BM25 alone stays the default. The contract has only 5 clauses, so these
figures are close to their ceiling; the errors are listed in the report file.

**Explanation faithfulness** (`python -m eval.run_llm_eval`, [results/llm_metrics.md](results/llm_metrics.md)).
[vericlaim/faithfulness.py](vericlaim/faithfulness.py) checks every explanation: every sentence
cites an id, every id exists and was retrieved, every number and date appears in what the
sentence cites, nothing contradicts the decision or route, the claimant is never called
fraudulent, injected text is not repeated, and every reason is kept. It runs inside the LLM step:
an unfaithful text is regenerated once with the problems listed, then replaced by the template.
To show that the checker can be trusted before any LLM is chosen, correct explanations from
130 claims are corrupted on purpose:

| Planted error | Caught |
|---|---|
| changed number, invented evidence id, unknown clause, flipped decision, accusation of fraud, uncited sentence, repeated injected text | 100% each |
| dropped reason | 98.6% (73/74) |
| false alarms on the clean explanations | 0% (0/130) |

The template explanation is faithful in 130/130 cases. A local NLI model
(DeBERTa-v3 MNLI) is reported next to the rules but is not a gate: it gives only 52% entailment
on correct sentences. The LLM section of the report reads "not run" until an endpoint is set in
`.env`; the same command then measures acceptance rate, fallbacks, determinism over 3 runs and
latency for whichever model is chosen.

## Audio (recorded statements)

`vericlaim/agents/audio_agent.py` transcribes a spoken statement (`.wav`, `.mp3`, `.m4a`, `.ogg`
attachment) and checks it against the written declaration.

```bash
pip install -r requirements-audio.txt     # Apple Silicon: mlx-whisper (GPU). Elsewhere: faster-whisper (CPU / CUDA)
python -m eval.run_audio_eval             # -> results/audio_metrics.md
python -m eval.generate_audio_claims      # macOS only: regenerates data/audio-claims/ with text-to-speech
```

**Model.** Whisper large-v3-turbo, run locally. On an M4 Pro, a 17 s French statement takes
1.4 s on the GPU with MLX and 9.0 s on the CPU with faster-whisper, with identical text. The
smaller `small` model was faster but misheard "avant gauche" (front left) as "avant-bauche", which
is the damage-zone word the agent has to compare, so we use the larger model. Decoding is greedy at
temperature 0, so a rerun gives the same text.

**What it extracts.** The incident date, incident type (negations such as "il n'y a pas eu de
choc" are handled), damage zone, amount and unverifiable circumstances. Each fact becomes an
`ev-audio-*` evidence that cites the segment it comes from as a media fragment
(`AUD-001-statement.m4a#t=0.0,8.1`), so a handler can listen to the exact sentence.

**How it affects the decision.** The recording never decides. The consistency auditor compares it
with the form:

| Contradiction | Severity | Route |
| --- | --- | --- |
| Incident date or incident type differs | material if transcript confidence ≥ 0.80, otherwise minor; in Darija, a difference in the year only is minor | fraud review (C-04) / human review |
| Damage zone differs from the declaration, or (when the declaration is vague, e.g. "lateral") from the estimate or the photos; left and right never agree | minor (+ `zone_mismatch` signal 0.15) | human review |
| Amount differs by more than 25% (same currency only: EUR with EUR, MAD with MAD) | minor | human review |
| No checkable fact, a Darija statement with fewer than two, or Darija without the Darija model | `audio_not_checked`, blocking | human review (a handler listens) |
| Recording silent, undecodable or not transcribed | unusable attachment, not blocking | unchanged |

A material contradiction adds the fraud signal `statement_contradiction` (weight 0.30). When the
statement agrees with the form, the covered decision cites it.

**Safeguards.** Whisper invents text in about 1% of transcripts (Koenecke et al., FAccT 2024).
Segments that are silence, repetition loops or known Whisper artefacts ("Sous-titres réalisés par
la communauté d'Amara.org") are dropped, and a transcript below 0.80 confidence can send a claim
to a human but never to fraud review. The agent does **not** analyse the voice itself: voice-stress
"lie detection" scored at chance level in field tests (NIJ, 2007).

**Languages.** Claim statements in Morocco are mostly in Darija or Arabic. Whisper has no Darija
language code (it reports `ar`), and its confidence is not reliable there: on AUD-011 (a Darija text
read by the macOS Arabic voice) it reported 0.91 confidence with a 31% word error rate. Darija is
therefore transcribed by a dedicated model and read by a dedicated rule set (below). A statement that
cannot be read is flagged as `audio_unparsed` and sent to human review, so a Darija statement that
contradicts the form never passes silently.

**Darija model.** On 523 real Moroccan clips (Casablanca test split, UBC-NLP),
[MoulSot v0.3](https://huggingface.co/atlasia/moulsot.v0.3) (Qwen3-ASR-1.7B fine-tuned on Darija,
Apache 2.0) gets **19.3%** of characters wrong, against **58.9%** for Whisper large-v3-turbo. It is
closer to the reference on 502 clips, against 13 for Whisper. Details and caveats (TV-drama clips,
possible overlap with MoulSot's training data) are in
[results/darija_asr_benchmark.md](results/darija_asr_benchmark.md). To reproduce, install
`requirements-darija.txt` and run `python -m eval.darija_asr_benchmark`.

The agent routes each recording as follows:

1. Whisper always runs first. Its silence and noise gate decides whether there is speech at all,
   because MoulSot invents text on silence.
2. A French or English transcript with confidence 0.80 or more is trusted as it is. On the 43 real
   Darija clips that Whisper labelled French or English, its confidence was at most 0.65.
3. Otherwise MoulSot transcribes the recording, with its output capped at 15 tokens per second of
   audio. The statement counts as Darija when Whisper reports another language or either transcript
   is mostly in Arabic script. MoulSot itself reports "Arabic" for everything, French included, so
   it cannot detect the language.
4. MoulSot's transcript replaces Whisper's unless it hits the cap, repeats itself or is empty. In
   that case Whisper's transcript is kept and the reason is recorded.

A Darija transcript keeps Whisper's text and time span alongside it, and its confidence is MoulSot's
benchmark character accuracy (0.80). MoulSot runs on Apple Silicon through mlx-audio
(`requirements-audio.txt`). Its 4 GB weights are only used once downloaded
(`huggingface-cli download atlasia/moulsot.v0.3 --exclude rng_state.pth`). Without them, or on
Windows and Linux, a Darija statement is not read (Whisper's Darija is too poor) and goes to a human.

**Darija facts.** [vericlaim/agents/darija.py](vericlaim/agents/darija.py) reads the MoulSot transcript
with rules, no model:
- Spelling is normalised (أ/ا, ة/ه, گ/ك, diacritics) and attached small words are removed
  ("فالباركينغ", "بالجنب").
- Numbers are read in Darija words ("سبعطاش" 17, "ألفين وستة وعشرين" 2026, "تمنطاش ألف وخمسمية"
  18 500), in standard Arabic ("السابع عشر") and in digits.
- Dates use month names in Darija, Arabic and French ("نونبر", "نوفمبر", "novembre"), or the month
  as a number ("سبعطاش فالشهر حداش").
- Money is converted to dirhams: 1 dirham = 20 rials = 100 centimes, and "مليون" alone about money is
  a million centimes, i.e. 10 000 MAD.
- The damaged side ("الليسر", "الشمال", "ليمن", "القدام", "اللور", "الباب") is read, but "راجع اللور"
  (reversing) is a direction, not a damaged part.
- The incident type is read with negation ("ما ضربت فحتى شي حاجة" is not a collision; "الموطور تخسر"
  is a mechanical failure). The word "الحادثة" (incident) is not a collision: every statement opens
  with it.
- Night, no witness and unknown circumstances are noted.

Each fact keeps the words it was read from. A Darija statement is only checked automatically when it
gives at least two of date, type, zone and amount.

The 15 scripted statements of the recording guide (variants A, B and C) are all read correctly, and
end to end each scenario reaches the route the guide expects (tests/test_darija.py,
tests/test_audio.py):

| | S1 agree | S2 date | S3 zone | S4 engine | S5 amount | S6 night | S7 everyday numbers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Route | automatic | fraud review | human review | fraud review | human review | automatic (weak signal) | automatic |

Spoken amounts in dirhams are only compared with a declared amount in dirhams (optional
`estimated_amount_mad` in claim.json): no exchange rate is guessed. A difference in the year alone
only sends a Darija claim to a human, because the speech model mishears years: on AUD-011 it heard
"2006" for "ألفين وستة وعشرين". These are typed or synthetic statements. Real recordings, collected
with [docs/audio/DARIJA_RECORDING_SCRIPTS.md](docs/audio/DARIJA_RECORDING_SCRIPTS.md), are the
final test.

**Results** on 11 synthetic statements (macOS voices: French, English, and one Arabic voice reading
Darija; see [results/audio_metrics.md](results/audio_metrics.md)): 10/11 decisions and routes
correct, about 0.9 s per statement, 0 claims wrongly sent to fraud review. Word error rate is 4.4%
on the 8 French and English statements and 31% on the Arabic-voiced Darija one. The error
is the noisy recording (10 dB SNR): the transcript degraded (confidence 0.69, "17" heard as "10"),
so the claim went to human review instead of being approved. That is the safe direction, and the
label was not changed to hide it.

**In the demo.** In the Claim view, the sidebar panel **🎙️ Add a recorded statement (live)**
attaches a microphone recording or an audio file to the open claim, and the whole pipeline runs
again on it: transcript, facts, comparison with the form, decision with citations, and the cited
seconds play back. The button **🎤 Live statement** opens the written declaration behind the
recording scripts (`CLM-DAR-001`: 17 November 2026, collision while parking, left side, 18 500 MAD),
so saying scenario S1 gives an automatic decision and S2 (another date) a fraud review. The set
**Darija statements (real voices)** also lists every recording put in `data/audio-real/` (named
`DAR-S<n>-<A|B|C>-<speaker>-<place>`), with the route its scenario expects shown above the
decision. Recordings stay on the machine. Transcription needs the speech models, so it runs live
only where they are installed; elsewhere the recording is attached and marked as not analysed.
The app keeps each transcript in memory, so clicking around a claim does not run the models again
(about 7 s for a 28 s Darija statement on an M4 Pro, then instant).

**Limits.** Text-to-speech voices are much cleaner than real phone calls; accuracy on real claim
calls is not measured. Darija facts are tested on written scripts and on one synthetic voice, not
yet on real recordings. The Darija word lists cover the recording scenarios, collisions, mechanical
failures and theft; glass and vandalism are not read in Darija. Spoken relative dates ("hier", "last Tuesday", "البارح") are not resolved. An optional
LLM extraction step (with each fact checked against a verbatim quote from the transcript) is not
built yet.

## Vision (VehiDE)

`vision/train_vehide.py` converts the VehiDE annotations to YOLO format, fine-tunes a YOLO11
detector and writes [results/vision_metrics.json](results/vision_metrics.json). The images
stay local and git-ignored, under the Apache 2.0 licence stated on Kaggle.

```bash
pip install -r requirements-vision.txt        # plus a CUDA build of PyTorch for GPU training
kaggle datasets download -d hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection -p data/vehide --unzip
python vision/train_vehide.py convert
python vision/train_vehide.py train --model yolo11m.pt --epochs 50 --device 0      # Apple Silicon: --device mps
python vision/train_vehide.py evaluate --model-name yolo11m
```

Then set `VERICLAIM_VISION_WEIGHTS=runs/vehide/weights/best.pt` in `.env`. The model in use
is published as the release
[vision-yolo11m-1024](https://github.com/zakariabouy/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/tag/vision-yolo11m-1024),
so the training can be skipped. It was trained on Kaggle (2× T4) with
`vision/kaggle/build.py full --push`; `python vision/kaggle_finish.py` downloads the run and
compares it with the current model.

**Results** on the 2,322 validation photos of the official split (11,621 training photos).
We first trained YOLO11n (640 px, 30 epochs, about 1 hour) and YOLO11m (640 px, 50 epochs,
about 4.5 hours) on an RTX 4070 laptop GPU. We then retrained YOLO11m at 1024 px to help with
small scratches and dents (50 epochs, 6.9 hours on Kaggle 2× T4). The rule was to swap it in
only if val mAP50 went up. It did, by 0.004, so the pipeline now uses it. The gain is small:
mAP50-95 and box precision went slightly down, while box recall went up. The earlier figures
are kept in [results/vision_metrics_yolo11n.json](results/vision_metrics_yolo11n.json) and
[results/vision_metrics_yolo11m_640.json](results/vision_metrics_yolo11m_640.json).

| Metric | YOLO11n, 640 px | YOLO11m, 640 px | **YOLO11m, 1024 px (in use)** |
| --- | ---: | ---: | ---: |
| mAP50 | 0.436 | 0.486 | **0.490** |
| mAP50-95 | 0.274 | 0.313 | **0.307** |
| Precision / recall (boxes) | 0.533 / 0.426 | 0.585 / 0.469 | **0.578 / 0.482** |
| Photos with at least one detection at conf ≥ 0.20 (the pipeline threshold) | 86.6% | 93.7% | **94.0%** |
| Same at conf ≥ 0.35 | 69.9% | 83.9% | **82.6%** |

Per class (mAP50, YOLO11m 1024 px): broken glass 0.82, missing part 0.63, broken light 0.55,
puncture 0.52, scratch 0.33, tear 0.31, dent 0.27. Compared with 640 px, puncture (+0.04),
scratch, tear, glass and lights improved, while dent (−0.02) and missing part (−0.01) dropped.
At 1024 px a photo takes about 120 ms on an Apple Silicon laptop.

**How the pipeline uses it.** A raster photo with at least one detection becomes an
`image_damage` evidence whose confidence is the detector's. Automatic approval needs a
confidence of 0.70 or more, so a weak detection still goes to a human. A photo with **no**
detection is recorded as `image_inconclusive` and sent to human review; it is never
reported as "no damage" and never raises a fraud signal, because the detector misses
damage on about 6% of really damaged photos.

**Caveats.** Every VehiDE photo shows damage, so we could not measure false alarms on
undamaged cars. The dataset contains 18 exact duplicate pairs, 5 of them across train and
validation, which we left in place to keep the official split. The detector does not locate
the vehicle zone, so the zone cross-check only applies to the SVG photos.

## Repository layout

```
README.md                      this page
JURY_GUIDE.md                  one command or screen per grading criterion
livrables/                     the report (PDF), the presentation video and the slides
vericlaim/            pipeline package (intake, agents/, contract_rag, analysis, arbiter, citations, guard, llm, letter, orchestrator)
app/                  Streamlit demo
eval/                 case generator, evaluation harness, perturbation matrix, robustness and acceptance runs
tests/                pytest: official cases, traceability, robustness, perturbations, units, vision, audio
vision/               VehiDE training and evaluation scripts
docs/                 our documentation, indexed in docs/README.md (report source, demo, robustness, acceptance)
results/              decisions, metrics and charts, written by the evaluation scripts
data/generated/       generated evaluation cases (synthetic)
data/audio-claims/    11 claims with a recorded statement (text-to-speech, synthetic)
contracts/, data/     starter kit (unchanged)
```

The other Markdown files at the root (`BRIEF.md`, `ARCHITECTURE.md`, `DATASETS.md`, `EVALUATION.md`,
`EVALUATOR_GUIDE.md`, `RESULTS_EXPECTATIONS.md`, `SUBMISSION.md`, `COLLABORATION.md`) and the `.docx` are
the organisers' starter kit, left unchanged. Their original README is kept as
[docs/STARTER_README.md](docs/STARTER_README.md).

## Limitations

* The rules and the generated labels were written by the same team from the same contract,
  so the generated test mostly measures extraction robustness and rule coverage. It does
  not measure real-world accuracy. A hidden, independently labelled set would be needed.
* Zone comparison is too lenient: a vague declared zone ("rear") is accepted against a more
  specific one ("rear right door"). This caused the 2 hold-out errors.
* Embedded instructions and circumstances outside the contract are detected with keyword
  patterns (French and English); a paraphrase can escape them.
* The fraud weights are set by hand, not learned, because no labelled fraud data was
  available. The score ranks cases for review and is never proof of fraud.
* The synthetic "photos" are SVGs. Real photos go through the VehiDE detector (mAP50 0.49).
  Without weights, or when it detects nothing, the photo is marked as not analysed or
  inconclusive and the claim goes to a human instead of being guessed.
* The contract has 5 clauses. The retrieval method is built for larger contracts but is
  only tested on this small one.
* There is no claims history, so reuse of the same estimate across claims is not detected yet.
* The letter is a template and must be validated by a handler before it is sent.

## Data and secrets

Only synthetic data is committed. VehiDE images, model weights, `.env` and Kaggle tokens are
git-ignored.
