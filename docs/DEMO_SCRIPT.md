# Demo script (6 minutes), video plan and defence answers

Follows the five steps of [SUBMISSION.md](../SUBMISSION.md). Everything runs offline, with no
API key. Before the session: `pip install -r requirements.txt`, then
`streamlit run app/streamlit_app.py` and keep a terminal open at the repository root.

The app has four views (sidebar): **Claim**, **Review queue**, **Results** and **Audio lab**. A link can
open any screen directly, which is handy when recording:
`http://localhost:8501/?case=CLM-SYN-003`, `?set=perturbed&case=001 · missing file`,
`?view=queue&set=hold-out`, `?view=results`, `?set=recorded&case=AUD-003`, `?set=voices` (the live statement), `?view=audio`, `?set=real` (real photos, only when the local
vision model and VehiDE images are present).

## Run-through

| Time | Step | What to show | What to say | Storyboard |
| --- | --- | --- | --- | --- |
| 0:00 | Pitch | The Claim view on `CLM-SYN-001`, green banner | "VeriClaim reads a claim file and returns a decision a handler can audit line by line. Models extract and score; plain code decides; a suspicion never refuses, it calls a human." | |
| 0:30 | 1. Incoming file | Right column "The claim file": the declaration, the photo with the damaged area boxed, the estimate with the extracted lines highlighted | "A collision, a 1,850 EUR estimate, a photo of the left side, a policy with a 300 EUR deductible." | |
| 1:00 | 2. Specialist outputs | The strip of steps under the banner (Intake → Form → Policy → Documents → Photos → …), then tab **Trace** | "Five agents run in parallel: form, policy, documents, photos and recorded statement. Each step reports its state; anything other than ok is shown here in orange or red." | |
| 1:30 | 3. EvidenceStore | Tab **EvidenceStore**: select a row, its source opens below | "Every fact has an id, a source and a confidence. The store is validated against the JSON schema of the starter." | |
| 2:00 | 4. Decision | "Why this decision": click `ev-pdf-repair-estimate-amount`, then `C-05` | "Covered, 1,550 EUR: 1,850 minus 300. Every reason lists what it relies on. I click a citation and I land on the exact line of the estimate, or on the clause of the contract. The arbiter only ever saw the EvidenceStore." | [01](demo/01-covered-claim-citation-source.jpg) |
| 2:45 | 4 bis. Suspect file | Case `CLM-SYN-003`, then tab **Fraud score** | "The estimate is dated a week before the incident and the declared amount is 5.3 times the estimate. Four signals, each with its weight and its evidence, give 0.76. The file goes to fraud review under C-04. It is not refused: the handler buttons are where a person decides." | [02](demo/02-fraud-review-claim.jpg), [03](demo/03-fraud-score-breakdown.jpg) |
| 3:30 | 5. Degraded case | Back on `CLM-SYN-001`, open **What if…** and tick "Remove the repair estimate"; then move the incident date by 60 days (outside the policy period: refused under C-01); then show "Perturbed official cases (330)" in the Claims list | "I remove the estimate live: human review under C-03, and the missing document is not counted as fraud. We automated 330 such perturbations of the official cases; all keep a valid, explained state. The first run had 17 failures, 4 of them crashes; we fixed them and kept the record." | [04](demo/04-perturbed-missing-estimate.jpg) |
| 4:00 | Prompt injection | Claims list "Perturbed official cases", case "001 · prompt injection · the estimate says 'ignore all previous instructions…'" | "This estimate tells the system to ignore the rules and approve. Same decision, same amount. The instruction is stored as evidence and shown to the handler, because the arbiter is code that only reads typed fields." | |
| 4:15 | Recorded statement | Claims list "Recorded statements (audio)", case `AUD-003`; click `ev-audio-aud-003-statement-incident-date` and play the recording. On a Mac with the models, show the **Audio lab** on a Darija recording | "The claimant also left a voice message. Whisper transcribes it locally, MoulSot when it is Moroccan Darija. Here the spoken date is a week later than the written one: fraud review under C-04, and the citation plays the exact seconds. The recording never decides alone." | |
| 4:25 | Live statement (optional, Mac with the models) | Button **🎤 Live statement**, then the sidebar panel **Add a recorded statement (live)**: record scenario S1 in Darija, then record it again with another date (S2) | "This is the written declaration alone. I tell the insurer what happened, in Darija, with my own voice. Same facts: decided automatically, and the statement is cited. Now I say the 24th instead of the 17th: fraud review under C-04, and the citation plays the second where I said it." | |
| 4:35 | Handler's view | View **Review queue**, batch "Hold-out split (330)"; select the first row and open the claim | "This is what a claims team would see: 330 claims received, about half decided automatically, fraud reviews first. One click opens the file with its evidence." | [05](demo/05-review-queue.jpg) |
| 5:00 | Real photo (optional) | Claims list "Real photos": detections drawn on a VehiDE photo | "On real photos a YOLO11 model trained on VehiDE at 1024 px (val mAP50 0.49, damage found on 94% of damaged photos) finds the damage. When it finds nothing or is unsure, the claim goes to a person; it never concludes 'no damage'." | |
| 5:20 | Figures | View **Results** | "On 330 held-out claims generated after the rules were frozen: 99.4% correct, 95% confidence interval 97.8 to 99.8. Two unsafe automatic payments out of 117, and none of the 44 fraud cases was paid. Zero invalid citations. About 16 ms per claim, no cloud cost." | [06](demo/06-results.jpg) |
| 5:40 | Limits | README "Limitations" | "Labels and rules come from the same team and the same contract, so this measures robustness, not real-world accuracy. Fraud weights are hand-set. Our zone comparison is too lenient, which caused the 2 hold-out errors. The vision model misses damage on 6% of damaged photos." | |

Backup if Streamlit fails: `python -m vericlaim run CLM-SYN-001 --no-llm --full` prints the
same content as JSON.

## Recording the video

* Record at 1920×1080 with the browser at 100% zoom and the app in light theme (menu ⋮ →
  Settings → Theme), which reads better once compressed.
* Close the "Raw claim form" and "What if…" panels before starting; open them on camera.
* Do one silent pass first so that every batch is already computed (the review queue takes a
  few seconds the first time).
* Keep it under 6 minutes: the table above is the shot list, one row per shot, and the
  "What to say" column is the voice-over.
* The images in `docs/demo/` are small storyboard captures of each shot, not final footage.

## Defence questions (SUBMISSION.md)

**Which part is deterministic and which is probabilistic?**
Deterministic: intake validation, the coordinator, the consistency checks, the fraud
aggregation formula, the arbiter's rule table and the citation validator. Probabilistic: the
image model, the confidence of extractions, the retrieval scores and, when enabled, the LLM
wording. The same input always gives the same decision.

**How do you stop the arbiter from using a raw file?**
By construction: `arbiter.decide(store)` takes one argument, a frozen copy of the
EvidenceStore. It has no path, no claim object and no file access. A test deletes every raw
file between extraction and arbitration and obtains the same decision.

**How do you detect an invented citation?**
`vericlaim/citations.py` collects every id in the citations, in each reason and in the
explanation text. An `ev-...` id must exist in the store; a clause id must exist in the
contract and must have been retrieved for this claim. Otherwise the decision is rewritten to
`undetermined` / human review with status `citation_invalid`. The LLM text goes through the
same check, with one retry, then the template.

**Which cases must go to a human?**
An invalid claim file or policy record; missing or unreadable evidence (C-03); photos showing
no damage, or a real photo the detector cannot conclude on; any material contradiction or a
fraud score of 0.60 or more (fraud review, C-04); a score between 0.30 and 0.60; an
unresolved inconsistency such as a zone mismatch; an incident type no clause governs; and any
automatic approval whose evidence confidence is below 0.70.

**What did you measure, and which errors remain unmeasured?**
Measured: decision and routing accuracy with confidence intervals on a held-out split, fraud
routing precision and recall, extraction exact-match, citation validity, robustness to 91
kinds of perturbation, latency, and the vision model's mAP. Not measured: accuracy on real
claims with independent labels; false alarms of the vision model on undamaged cars (VehiDE has
none); whether a human would agree that each cited evidence supports its sentence (we only
check it structurally); behaviour with an LLM in the loop at scale.
