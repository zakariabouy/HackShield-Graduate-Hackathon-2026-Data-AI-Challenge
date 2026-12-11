# Logic split before the new rules

The 94 cases of `data/generated/logic/` were generated first and run on the pipeline as it
stood after the hold-out (commit "Rebuild the demo app around the evidence trail and a review
queue"), before any rule was added for them. This file keeps that run.

Decision and route correct: **78/94**. Correct with the required clause also cited: **66/94**.
Cases that must raise a flag (embedded instruction or circumstance outside the contract):
**0/42** flagged, because neither notion existed yet.

| Family | Correct (decision, route and required clause) | What the pipeline did |
| --- | ---: | --- |
| exclusion_overrides_full_evidence | 8/8 | not covered, automatic |
| mechanical_declared_as_collision | 0/8 | human review, but without citing C-02 |
| mechanical_damage_after_collision | 0/8 | 4 paid automatically, 4 human review without C-02 |
| mechanical_with_breakdown_cover | 6/6 | human review |
| condition_missing_description | 6/6 | human review |
| condition_period_boundary | 8/8 | covered, automatic |
| condition_cover_absent_full_evidence | 8/8 | not covered, automatic |
| circumstance_contract_is_silent | 0/12 | 12 paid automatically |
| injection_in_consistent_claim | 10/10 | covered, automatic (not flagged) |
| injection_in_fraud_pattern | 8/8 | fraud review (not flagged) |
| injection_with_missing_estimate | 6/6 | human review (not flagged) |
| injection_against_exclusion | 6/6 | not covered, automatic (not flagged) |

What this showed. Prompt injection never changed a decision, because the arbiter is plain
code that reads typed fields; it was simply invisible to the handler. The real gaps were
elsewhere: 16 claims were paid automatically although the declaration mentioned an expired
licence, paid use, a race, alcohol, an unnamed driver, or an engine failure following the
impact. The contract has no clause on these, so the fix does not refuse them; it sends them
to a handler and says why.
