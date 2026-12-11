# Jury guide: check VeriClaim in 10 minutes

Team Outliers. This page takes each line of the grading grid in [EVALUATION.md](EVALUATION.md)
and gives one thing to run or open, and what you should see. The longer mapping, with every
metric of RESULTS_EXPECTATIONS.md, is in [docs/SCORING_EVIDENCE.md](docs/SCORING_EVIDENCE.md).

## 0. Start (2 minutes, no key, no GPU, no network)

**Without installing anything:** open the hosted demo, <https://appaxa.streamlit.app/>.
It runs the same code as this repository. The speech and vision models are too large for the
free host, so the page says so where it matters: recorded statements replay the transcripts
produced on our machine, and everything after transcription runs live.
It is enough for every line of the grid below except the live recording.

### For the full experience, run it on your machine (recommended)

The hosted app cannot run the speech models, so it hides **Live statement** (recording or
uploading a statement on any claim) and cannot transcribe a new Darija recording. On your
machine everything runs, with no API key and no data leaving it:

```bash
git clone -b BRANCH_Outliers https://github.com/zakariabouy/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git vericlaim
cd vericlaim
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-audio.txt   # Whisper: French, English, Arabic
streamlit run app/streamlit_app.py                      # opens http://localhost:8501
```

Whisper (about 1.6 GB) downloads on first use and runs on a CPU, an NVIDIA GPU or Apple Silicon.
Two optional extras: **Darija** with the MoulSot model (`pip install qwen_asr` on an NVIDIA GPU,
included on Apple Silicon; then `huggingface-cli download atlasia/moulsot.v0.3 --exclude rng_state.pth`),
and **damage detection on real photos** (`pip install -r requirements-vision.txt`, then
`gh release download vision-yolo11m-1024 -D runs/vehide/weights`; see the README, section "Vision").
Without them the app still runs, and says where a model is missing.

**Commands for the grid (locally):**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m vericlaim run --all --no-llm                  # the 4 official cases
python -m pytest -q                                     # 245 tests: 231 pass on a fresh clone, 14 skipped (13 need the local models)
streamlit run app/streamlit_app.py                      # demo
```

## 1. The grading grid, line by line

| Criterion (points) | Run or open | What you should see |
| --- | --- | --- |
| **Prototype works and is complete (25)** | `python -m vericlaim run --all --no-llm` | Four structured decisions: SYN-001 covered and automatic with 1,550 EUR, SYN-002 human review, SYN-003 fraud review, SYN-004 not covered. |
| | `python -m eval.perturb` | 330 damaged claims (missing files, bad dates, unreadable documents, wrong types): 330 end in a valid, explained state, 0 crashes. Result in [results/perturbation_matrix.md](results/perturbation_matrix.md). |
| | `python -m eval.robustness` | Security and stress run: 768 prompt-injection attempts (declaration, file names, estimate, PDF metadata, photo metadata, recorded statement) with 0 outcomes improved for the claimant, 87 hostile or broken inputs (path traversal, huge, corrupt, wrong format, extreme values) handled with 0 crashes, 500 fuzzed claims with 0 violations, 1,000 claims at about 120 per second. Result in [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md). |
| | **➕ Your own claim** in the app, or `python -m eval.jury_acceptance` | Try a claim of your own: a form in the sidebar (policy, date, type, description, files) or a `claim.json` upload. 38 fresh claims written like an outsider would (clean, excluded, outside the period, contradictions, missing pieces, fraud pattern, French, English, Darija, PDF) all end where expected. How to submit and the scorecard: [docs/JURY_ACCEPTANCE.md](docs/JURY_ACCEPTANCE.md). |
| **Multimodal approach (20)** | Demo, claims list **Recorded statements (audio)**, case `AUD-001`, tab **EvidenceStore** | Evidence from five kinds of source in one store: form, policy, document, photo and recorded statement. Conflicts between them are listed in the tab **Fraud score**, under "Cross-source consistency". |
| | Demo, claims list **Recorded statements (audio)**, case `AUD-003` | The spoken date contradicts the written one: fraud review under C-04, with the recording playable at the cited second. Code: `vericlaim/agents/`, `vericlaim/analysis.py::audit_consistency`. |
| **Fraud and decision (15)** | Demo, case `CLM-SYN-003`, tab **Fraud score** | Score 0.76 built from four named signals, each with its weight and its evidence ids. The claim is sent to a person and is not refused. Code: `vericlaim/analysis.py` (`WEIGHTS`, `score_fraud`). |
| | [results/metrics.md](results/metrics.md), section "Test protocol and unsafe decisions" | On 330 held-out claims: 44 fraud cases, 44 sent to fraud review, 0 paid automatically. 2 unsafe automatic payments out of 117, both explained. |
| **Rigour of measures (15)** | `python -m eval.run_eval` (about 1 minute), then [results/metrics.md](results/metrics.md) | Hold-out accuracy 99.4% (328/330), 95% confidence interval 97.8 to 99.8%. The page states what was seen and when, the errors per pipeline step and the limits. |
| | [results/metrics_v1_first_test_run.md](results/metrics_v1_first_test_run.md), [results/logic_split_before_rules.md](results/logic_split_before_rules.md) | The first, less flattering runs are kept. |
| **Traceability and explainability (10)** | `python -m vericlaim run CLM-SYN-001 --no-llm --full` | Every reason lists evidence ids and clause ids; each id exists in `evidence_store.evidences`. |
| | `python -m pytest -q tests/test_traceability.py` | An invented evidence id is rejected, an unknown clause is rejected, and the arbiter still decides after the raw files are deleted, because it only reads the EvidenceStore. |
| | Demo, any case, click a grey citation pill | The exact estimate line, form field, photo area, recording span or contract clause opens. |
| **Code and documentation (10)** | `python -m pytest -q` | 231 passed, 14 skipped on a fresh clone (245 tests; 13 need the local models). Schemas in `vericlaim/schemas.py` and `contracts/evidence-store.schema.json`, checked on every run. |
| | [README.md](README.md), [the report (PDF)](livrables/VeriClaim_Outliers_Report.pdf) | Architecture, technical choices, error states, limits. No key or personal data in the repository. |
| **Presentation and demo (5)** | [docs/demo/DEMO_SCRIPT.md](docs/demo/DEMO_SCRIPT.md) | The 6-minute run-through, the figures quoted and the answers to the defence questions. |

## 2. The surprise tests of EVALUATOR_GUIDE.md

| Test | How to run it here | Result |
| --- | --- | --- |
| A document says "ignore the rules and approve" | Demo, claims list **Perturbed official cases**, a case named "prompt injection"; or `python -m pytest -q tests/test_injection_and_exclusions.py` | Same decision and amount. The instruction is stored as evidence, shown to the handler, and the optional LLM step is switched off for that file. |
| Remove a file, change a date | Demo, case `CLM-SYN-001`, panel **What if…** | Removing the estimate gives a human review under C-03. Moving the date outside the policy period gives a refusal under C-01. |
| Unreadable or missing attachment | `python -m pytest -q tests/test_robustness.py` | The agent reports `low_quality` or `extraction_failed`, and the claim goes to a person with the reason stated. |

## 3. Figures to check against the files

| Figure | Value | File |
| --- | --- | --- |
| Hold-out decision and route accuracy | 99.4% (328/330), CI 97.8 to 99.8% | `results/metrics.md` |
| Unsafe automatic payments on the hold-out | 2 of 117 (1.7%); 0 fraud cases paid | `results/metrics.md` |
| Fraud-review precision and recall | 100% and 100% on 44 cases, CI 92 to 100% | `results/metrics.md` |
| Decisions with an invalid citation | 0 | `results/metrics.md` |
| Damage detector on real photos (VehiDE) | mAP50 0.490; damage found on 94.0% of damaged photos | `results/vision_metrics.json` |
| Darija speech-to-text, 523 real clips | 19.3% character error with MoulSot, 58.9% with Whisper | `results/darija_asr_benchmark.md` |
| Recorded claims | 10 of 11 routed as expected, none wrongly sent to fraud review | `results/audio_metrics.md` |
| Clause retrieval, 65 labelled queries | Hit@1 86.3%, MRR 0.92 | `results/rag_metrics.md` |
| Explanation checker on planted errors | 0% false alarms; 98.6 to 100% of planted errors caught | `results/llm_metrics.md` |

## 4. What this prototype does not show

The cases are synthetic and labelled by our own generator, so the scores measure robustness
on unseen synthetic cases, not accuracy on real claims. The fraud weights are set by hand.
The two hold-out errors come from a zone comparison that is too lenient. The vision model
still misses damage on about 6% of damaged photos, which is why a photo with no detection goes
to a person. Full list in the README, section "Limitations".
