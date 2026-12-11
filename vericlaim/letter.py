"""Settlement / information letter drafted from the decision record only."""

from __future__ import annotations

from .schemas import DecisionRecord


def draft(record: DecisionRecord) -> str:
    head = f"Subject: your claim {record.claim_id}\n\nDear policyholder,\n\n"
    if record.decision == "covered":
        body = (f"We have reviewed your claim and it is covered under your policy. The eligible amount, after the "
                f"deductible, is {record.eligible_amount_eur:.2f} EUR. Payment will be issued once the repair invoice is received.")
    elif record.decision == "not_covered":
        clauses = ", ".join(c for c in record.citations if not c.startswith("ev-"))
        body = (f"After review, we are unable to cover this claim. The reason is set out in clause(s) {clauses} of your "
                "contract. You may contest this decision by replying to this letter with any additional information.")
    elif record.route == "fraud_review":
        body = ("Your claim requires additional verification before a decision can be made. A claims specialist will "
                "contact you to clarify some elements of your file. This is a standard step and no conclusion has been reached.")
    else:
        body = ("Your claim is being reviewed by a claims handler. Some documents are missing or need to be checked; "
                "we will contact you if further information is required.")
    return head + body + "\n\nThis draft was generated automatically and must be validated by a handler before sending.\n"
