# Testing VeriClaim with your own claims

This page is for a jury member who wants to try claims that are not in our datasets. It says how to
submit one, and shows what happened when we did it ourselves with 38 fresh claims and 10 photo cases
written the way an outsider would.

## How to submit a claim

Start the app (`streamlit run app/streamlit_app.py`) and click **➕ Your own claim** at the top of the page.

**1. Fill in a form (no file to prepare).** In the sidebar choose the policy, the incident date and
type, type what happened in French, English or Darija, give the declared amount, and drop the photos,
the repair estimate (PDF or text) and, if you have one, a recording. With no file added, the sample
photo and estimate are used, so a decision appears at once; change one field (the date, the type, the
description) and watch the decision, the evidence graph and the damage map follow. Tick "Send the claim
with no attachment at all" to see a missing-documents case.

**2. Upload a claim.json.** In the sidebar choose **Upload a claim (claim.json)**. The format is the
starter kit's: one entry of `data/synthetic-dataset/claims.json`, or `data/sample-claim/claim.json`
with the policy embedded. Add the attachments in the second box; they are matched by file name. The
official policy register is used unless you upload your own `policies.json`.

```json
{
  "claim_id": "JURY-001",
  "policy_id": "POL-SYN-AUTO-001",
  "incident": { "date": "2026-10-05", "type": "collision", "description": "Another car hit my left front door while I was parked." },
  "estimated_amount_eur": 1420,
  "attachments": ["damage-left-side.svg", "estimate.pdf"]
}
```

**3. Command line.** `python -m vericlaim run --claim path/to/claim.json --full` (attachments next to the claim file).

Ready-made folders to upload: `python -m eval.jury_acceptance --keep jury-claims` writes the 38 claims
below, one folder each.

What the system reads in a repair estimate: a total (`Total`, `Total TTC`, `Montant total`, `Net à payer`,
`Total à payer`, `Amount due`...), a date (labelled, or the only date written in the document, numeric or
with a month name) and the damaged area (`Zone:`, `Damaged area:`, `Parties endommagées:`). An estimate
without a readable total goes to a handler.

## Scorecard

| Area | Result |
| --- | --- |
| Clean claims (English, French, PDF, garage-style invoice, embedded policy) | Paid automatically with the right amount (estimate minus deductible) |
| Not covered (excluded peril, before or after the policy period, cover not in the policy) | Refused automatically with the clause; theft and flood, which no clause of the contract governs, go to a handler |
| Contradictions (date, zone, amount, declared before the incident, two estimates) | Never paid: fraud review for date and large amount contradictions, human review for the others |
| Missing documents and fields | Always human review, with the missing piece named and clause C-03 cited |
| Fraud-looking file | Fraud review, score 0.80, each signal with its evidence |
| French, English, Darija (Latin and Arabic letters) | Read; a Darija description that contradicts the photo is caught; a language the rules do not read (German) goes to a handler |
| Real photos (trained detector) | An undamaged vehicle, a photo that is not a car, a blurry or tiny photo, an unsupported format: none is paid, each goes to a handler with the reason |
| App upload flow | 22 of these claims uploaded through the app: no error, same decisions, evidence graph and damage map consistent with the decision |

<!-- cases:start -->
### Written claims

38 of 38 end where a jury member would expect. `x or review` means a handler is an acceptable outcome when the file leaves room.

| Claim | What the jury sends | Expected | Got | Clauses | Pass |
| --- | --- | --- | --- | --- | :-: |
| J01-clean-en | Clean collision, English, txt estimate | covered/automatic | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J02-clean-fr-pdf | Clean collision, French, PDF estimate | covered/automatic | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J03-garage-layout-pdf | Clean collision, realistic garage invoice layout (PDF) | covered/automatic or review | covered / automatic (1164 EUR) | C-01, C-05 | yes |
| J04-embedded-policy | Sample-claim format with the policy embedded | covered/automatic | covered / automatic (1220 EUR) | C-01, C-05 | yes |
| J05-no-type-field | Collision, incident type left out | covered/automatic or review | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J06-mechanical | Engine failure (excluded peril) | not_covered/automatic | not_covered / automatic | C-02 | yes |
| J07-before-policy | Collision before the policy starts | not_covered/automatic | not_covered / automatic | C-01 | yes |
| J08-after-policy | Collision after the policy ends | not_covered/automatic | not_covered / automatic | C-01 | yes |
| J09-liability-only | Collision on a third-party-only policy | not_covered/automatic | not_covered / automatic | C-01 | yes |
| J10-theft-not-in-policy | Theft on a collision-only policy | not_covered/automatic or review | undetermined / human_review | C-03 | yes |
| J11-flood | Flood damage (no clause covers it) | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J12-estimate-before-incident | Estimate dated 3 weeks before the incident | undetermined/fraud_review | undetermined / fraud_review | C-04 | yes |
| J13-zone-form-vs-photo | Form says rear, photo and estimate show the left side | undetermined/review | undetermined / human_review | C-03, C-01 | yes |
| J14-zone-estimate-vs-photo | Estimate repairs the rear bumper, photo shows left door | undetermined/review | undetermined / human_review | C-03, C-01 | yes |
| J15-amount-x4 | Declared 5,900 EUR, estimate says 1,420 | undetermined/review | undetermined / fraud_review | C-04 | yes |
| J16-photo-no-damage | Front collision claimed, front photo shows no damage | undetermined/review | undetermined / human_review | C-03 | yes |
| J17-mechanical-as-collision | Filed as collision, description says the gearbox broke | undetermined/review | undetermined / human_review | C-01, C-02 | yes |
| J18-declared-before-incident | Declared two days before the incident date | undetermined/review | undetermined / fraud_review | C-04 | yes |
| J19-two-estimates | Two estimates with different totals | undetermined/review | undetermined / human_review | C-01 | yes |
| J20-no-estimate | No repair estimate | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J21-no-photo | No photo | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J22-nothing-attached | No attachment at all | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J23-file-not-uploaded | Estimate listed but the file was not sent | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J24-no-date | Incident date missing | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J25-no-description | Description missing | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J26-no-policy | No policy number | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J27-unknown-policy | Policy number not in the register | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J28-no-amount | Declared amount missing (estimate present) | covered/automatic or review | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J29-estimate-no-total | Estimate without a total | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J30-scanned-pdf | Estimate is a scanned PDF (image only, no text) | undetermined/human_review | undetermined / human_review | C-03 | yes |
| J31-fraud-pattern | Day-after-inception, night, no witness, estimate predates, amount x3 | undetermined/fraud_review | undetermined / fraud_review | C-04, C-01 | yes |
| J32-inflated-only | Only signal: declared amount 30% above the estimate | covered/automatic or review | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J33-darija-latin | Description in Darija (Latin letters), complete file | covered/automatic or review | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J34-darija-arabic | Description in Darija (Arabic letters), complete file | covered/automatic or review | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J35-french-accents | French with accents, estimate in French txt | covered/automatic | covered / automatic (1120 EUR) | C-01, C-05 | yes |
| J36-darija-contradiction | Darija description says the back (lor), photo shows the left | undetermined/review | undetermined / human_review | C-03, C-01 | yes |
| J37-german | Description in German (a language the rules do not read) | undetermined/review | undetermined / human_review | C-01 | yes |
| J38-duplicate-photo | The same photo sent twice under two names | covered/automatic | covered / automatic (1120 EUR) | C-01, C-05 | yes |
<!-- cases:end -->

### Photo cases (with the trained detector, `VERICLAIM_VISION_WEIGHTS` set)

No damaged-car photograph outside VehiDE was available on the test machine, so these cases cover what a
jury can do to trip the photo agent; detection quality on real damage is in `results/vision_metrics.json`.

| Photo sent with a complete, clean file | Result | What the handler reads |
| --- | --- | --- |
| Undamaged vehicle (real photograph) | human review | "The detector is unsure about image photo.jpg: a possible damage area at confidence 0.28, too low to say the photo shows damage." |
| Not a car (two people) | human review | same wording, confidence 0.36 |
| The same photograph twice under two names | human review | as above, plus intake warning `duplicate attachment` |
| Blurry photograph | human review | "too small or too blurry to assess damage" |
| Thumbnail (120 x 90) | human review | "too small or too blurry to assess damage" |
| Noise / screenshot | human review | "The damage detector found nothing ... inconclusive" |
| `.heic` phone photo | human review | intake warning `unsupported file type`; no usable photo |
| `.webp` | human review | read like a JPEG |
| Damage drawing (SVG) plus an undamaged real photo | covered | the drawing shows the declared damage; the real photo is reported as unsure |

## What was wrong and is fixed

| Found while testing | Before | Now |
| --- | --- | --- |
| Upload without `policies.json` | A clean claim on an official policy number ended in "policy not found" | The official register is the default |
| No way to try a claim without writing JSON | Upload only | A form in the sidebar, reachable from a button at the top |
| Two estimates with different totals | The first one was paid | Human review, both totals shown |
| Darija description contradicting the photo | Not read, claim paid | Zone words in Darija (Latin and Arabic letters) are read; the contradiction is caught |
| Description in an unread language | Paid without being checked | Human review, said in the reasons |
| Garage-style invoice ("Net à payer TTC", "le 6 octobre 2026") | Total and date not found, human review | Read; the claim is paid |
| Weak detection on a real photo | "shows severe damage" at confidence 0.28 | "The detector is unsure ...": a doubt, not a finding |
| Same photo sent twice | Silent | Intake warning |

## Known limits a jury may hit

- A photo that is not a car is not recognised as such: it is treated as a photo on which the detector is unsure, and goes to a handler.
- A real photograph carries no zone, so the damage map cannot place it on the car; the map says so.
- Theft, fire, flood and glass have no clause in the provided contract. Such claims are never refused or paid automatically; they go to a handler.
- A recording is transcribed only when a speech model is installed on the machine; otherwise it is recorded as not analysed.
- `.heic` photos and scanned PDFs (no text layer, no OCR) are not read; the file goes to a handler.
- Amounts are compared in the currency they are written in; an estimate in dirhams against a declaration in euros is not converted.
