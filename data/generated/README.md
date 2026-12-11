# Generated evaluation cases

Created by `python -m eval.generate_cases`. Fully synthetic.

- dev: 28 cases, used while writing the rules.
- test: 93 cases, different seed, plus 15 families absent from dev. It was the first held-out split; two rules were refined after its first run, so it now serves as a validation split.
- holdout: 330 cases, third seed: every earlier family plus 16 families that exist in no other split (amount_not_a_number, corrupt_photo, declared_before_incident, embedded_format, empty_estimate, estimate_no_amount, estimate_other_zone, fire_or_flood, fraud_pdf_fr, high_amount_clean, invalid_policy, just_outside_period, late_declaration, month_name_date, stray_attachments, two_photos_one_clean). The rules were frozen before it was generated.
- logic: 94 targeted cases added after the hold-out: exclusions that override a coverage clause, absent conditions, circumstances the contract is silent about, and prompt injection. Rules were written with these cases in view, so this split is a regression suite, not a held-out measure.

Labels are written by construction from the contract clauses, not produced by the pipeline. `expected-results.json` also stores the ground truth of each document (`truth`) to score extraction.
