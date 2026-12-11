# Documentation index

Team Outliers wrote everything listed here. The organisers' starter kit sits at the root of the
repository and is unchanged; it is listed at the bottom of this page.

## Start here

| Document | What it is |
| --- | --- |
| [README.md](../README.md) | What the prototype does, how to run it, results and limitations |
| [JURY_GUIDE.md](../JURY_GUIDE.md) | One command or screen per grading criterion |
| [livrables/](../livrables/README.md) | The report (PDF, 18 pages), the presentation video and the slides |

## Evidence for the jury

| Document | What it is |
| --- | --- |
| [SCORING_EVIDENCE.md](SCORING_EVIDENCE.md) | Each grading criterion, with the file or command that supports it |
| [JURY_ACCEPTANCE.md](JURY_ACCEPTANCE.md) | How to submit a claim of your own, and 38 hand-written claims with their outcome |
| [ROBUSTNESS.md](ROBUSTNESS.md) | Prompt injection, hostile and broken files, random mutations, load |

## Report

| Document | What it is |
| --- | --- |
| [report/report.tex](report/report.tex) | LaTeX source of the report |
| [report/build_report.py](report/build_report.py) | Builds the PDF with pdflatex |

## Demo

| Document | What it is |
| --- | --- |
| [demo/DEMO_SCRIPT.md](demo/DEMO_SCRIPT.md) | The six-minute run-through and the figures quoted |
| [demo/README.md](demo/README.md) | The demo videos: what they show, and the narration script |
| [demo/MAKING_THE_VIDEO.md](demo/MAKING_THE_VIDEO.md) | How the videos are recorded from the running app |
| [demo/VOICEOVER.md](demo/VOICEOVER.md) | What to record for the voice-over version |
| `demo/*.jpg`, `demo/*.png` | Screenshots of the interface |

## Audio and Darija

| Document | What it is |
| --- | --- |
| [audio/DARIJA_RECORDING_SCRIPTS.md](audio/DARIJA_RECORDING_SCRIPTS.md) | Scripts for recording real Darija statements, with the expected route of each |

## Results

The files in [`results/`](../results) are written by the evaluation scripts and are not edited by hand.

| Document | Written by |
| --- | --- |
| [metrics.md](../results/metrics.md) | `python -m eval.run_eval` (all splits, safety counts, errors) |
| [perturbation_matrix.md](../results/perturbation_matrix.md) | `python -m eval.perturb` |
| [rag_metrics.md](../results/rag_metrics.md) | `python -m eval.run_rag_eval` (clause retrieval) |
| [llm_metrics.md](../results/llm_metrics.md) | `python -m eval.run_llm_eval` (explanation faithfulness) |
| [audio_metrics.md](../results/audio_metrics.md) | `python -m eval.run_audio_eval` (recorded claims) |
| [darija_asr_benchmark.md](../results/darija_asr_benchmark.md) | The comparison of the two speech models on Darija |
| [metrics_v1_first_test_run.md](../results/metrics_v1_first_test_run.md), [logic_split_before_rules.md](../results/logic_split_before_rules.md) | First runs, kept as they were before any correction |

## Organisers' starter kit (unchanged)

`BRIEF.md`, `ARCHITECTURE.md`, `DATASETS.md`, `EVALUATION.md`, `EVALUATOR_GUIDE.md`,
`RESULTS_EXPECTATIONS.md`, `SUBMISSION.md`, `COLLABORATION.md` and the project sheet (`.docx`) at the
root, `contracts/` and `data/synthetic-dataset/`, `data/sample-claim/`, `data/vehide/`. The starter's
own README is kept as [STARTER_README.md](STARTER_README.md).
