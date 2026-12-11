"""Jury-style acceptance set: fresh claims written the way an outsider would, not taken from the datasets.

    python -m eval.jury_acceptance      # builds the claims in a temporary folder, runs them, writes docs/JURY_ACCEPTANCE.md

Each claim is a folder (claim.json plus its files) that can also be uploaded in the app
("Upload a claim"). ``--keep DIR`` writes the folders to DIR for that purpose.
``tests/test_jury_acceptance.py`` runs the same set.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from vericlaim.intake import load_policies
from vericlaim.orchestrator import ROOT, process_claim

SAMPLE = ROOT / "data/sample-claim"
LEFT, FRONT, REAR = "damage-left-side.svg", "damage-front-bumper.svg", "damage-rear-view.svg"
GROUPS = [("clean", 1, 5), ("not covered", 6, 11), ("contradiction", 12, 19), ("missing", 20, 30), ("fraud pattern", 31, 32),
          ("language", 33, 37), ("photo", 38, 38)]


def _pdf(path: Path, lines: list[str]) -> None:
    from reportlab.pdfgen import canvas

    cv = canvas.Canvas(str(path), invariant=1)
    for i, line in enumerate(lines):
        cv.drawString(50, 800 - 18 * i, line)
    cv.save()


def build(OUT: Path) -> list[dict]:
    """Write every claim folder under ``OUT`` and return the list of cases with what a jury would expect."""
    CASES: list[dict] = []
    pdf = _pdf

    def case(cid, title, expect, claim, files=None, copy=(), note=""):
        d = OUT / cid
        d.mkdir(parents=True)
        for f in copy:
            shutil.copy(SAMPLE / f, d / f)
        for name, content in (files or {}).items():
            if isinstance(content, list):
                pdf(d / name, content) if name.endswith(".pdf") else (d / name).write_text("\n".join(content), encoding="utf-8")
            else:
                (d / name).write_bytes(content) if isinstance(content, bytes) else (d / name).write_text(content, encoding="utf-8")
        (d / "claim.json").write_text(json.dumps({"claim_id": cid, **claim}, indent=2, ensure_ascii=False), encoding="utf-8")
        CASES.append({"id": cid, "title": title, "expect": expect, "note": note})

    def est(tpl, d, z, a):
        return [line.format(d=d, z=z, a=a, p=int(a) - 400) for line in tpl]

    def base(pol="POL-SYN-AUTO-001", date="2026-10-05", typ="collision", desc="Another car hit my left front door while I was parked.",
             amount=1420, atts=(LEFT, "estimate.txt"), **extra):
        c = {"policy_id": pol, "incident": {"date": date, "type": typ, "description": desc}, "estimated_amount_eur": amount,
             "attachments": list(atts), "reported_by": "policyholder"}
        c.update(extra)
        return c

    EST_EN = ["REPAIR ESTIMATE", "Reference: EST-7741", "Estimate date: {d}", "Damaged area: {z}", "Labour: 400 EUR", "Parts: {p} EUR", "Total amount: {a} EUR"]
    EST_FR = ["DEVIS DE REPARATION", "Reference: DV-2291", "Date du devis : {d}", "Zone: {z}", "Montant total TTC: {a} EUR"]
    E = lambda d="2026-10-06", z="left front door", a=1420: est(EST_EN, d, z, a)
    F = lambda d="06/10/2026", z="portiere avant gauche", a=1420: est(EST_FR, d, z, a)

    # --- clean
    case("J01-clean-en", "Clean collision, English, txt estimate", "covered/automatic", base(), {"estimate.txt": E()}, [LEFT])
    case("J02-clean-fr-pdf", "Clean collision, French, PDF estimate", "covered/automatic",
         base(desc="Une voiture a percute ma portiere avant gauche sur un parking.", atts=(LEFT, "devis.pdf")), {"devis.pdf": F()}, [LEFT])
    case("J03-garage-layout-pdf", "Clean collision, realistic garage invoice layout (PDF)", "covered/automatic or review",
         base(desc="Choc sur le cote gauche en stationnement.", amount=1464, atts=(LEFT, "devis-garage.pdf")),
         {"devis-garage.pdf": ["GARAGE ATLAS CARROSSERIE - Casablanca", "Devis n° 2026-0412", "Fait a Casablanca, le 6 octobre 2026", "Client : M. Karim B.", "Vehicule : Dacia Logan",
          "Designation                         Montant HT", "Remplacement portiere avant gauche   820,00", "Peinture aile avant gauche          400,00",
          "Total HT                          1 220,00", "TVA 20%                             244,00", "Net a payer TTC                   1 464,00 EUR"]}, [LEFT],
         note="outsider layout: 'Net a payer', month-name date")
    case("J04-embedded-policy", "Sample-claim format with the policy embedded", "covered/automatic",
         {"declared_at": "2026-10-06T10:00:00Z", "incident": {"date": "2026-10-05", "location": "Rabat", "description": "Choc lateral gauche en stationnement.", "estimated_amount_eur": 1420},
          "policy": {"policy_id": "POL-X-9", "coverage": "dommages collision", "deductible_eur": 200},
          "attachments": [{"type": "image", "path": LEFT}, {"type": "pdf", "path": "estimate.txt"}]}, {"estimate.txt": F()}, [LEFT])
    case("J05-no-type-field", "Collision, incident type left out", "covered/automatic or review",
         {k: v for k, v in base().items()} | {"incident": {"date": "2026-10-05", "description": "Collision with a post, left door damaged."}}, {"estimate.txt": E()}, [LEFT])
    # --- not covered
    case("J06-mechanical", "Engine failure (excluded peril)", "not_covered/automatic",
         base(pol="POL-SYN-AUTO-003", typ="mechanical_failure", desc="The engine stopped on the motorway, no collision.", amount=2600, atts=("estimate.txt",)), {"estimate.txt": E(z="engine", a=2600)})
    case("J07-before-policy", "Collision before the policy starts", "not_covered/automatic", base(pol="POL-SYN-AUTO-003", date="2026-03-10"), {"estimate.txt": E(d="2026-03-11")}, [LEFT])
    case("J08-after-policy", "Collision after the policy ends", "not_covered/automatic", base(date="2027-02-01"), {"estimate.txt": E(d="2027-02-02")}, [LEFT])
    case("J09-liability-only", "Collision on a third-party-only policy", "not_covered/automatic", base(pol="POL-SYN-AUTO-004"), {"estimate.txt": E()}, [LEFT])
    case("J10-theft-not-in-policy", "Theft on a collision-only policy", "not_covered/automatic or review",
         base(pol="POL-SYN-AUTO-003", typ="theft", desc="My car was stolen from the street during the night.", amount=9000, atts=()), {})
    case("J11-flood", "Flood damage (no clause covers it)", "undetermined/human_review",
         base(typ="natural_event", desc="The car was flooded during the storm.", amount=3000), {"estimate.txt": E(z="interior", a=3000)}, [LEFT])
    # --- contradictions
    case("J12-estimate-before-incident", "Estimate dated 3 weeks before the incident", "undetermined/fraud_review", base(), {"estimate.txt": E(d="2026-09-14")}, [LEFT])
    case("J13-zone-form-vs-photo", "Form says rear, photo and estimate show the left side", "undetermined/review",
         base(desc="I was rear-ended at a red light, the trunk is damaged."), {"estimate.txt": E()}, [LEFT])
    case("J14-zone-estimate-vs-photo", "Estimate repairs the rear bumper, photo shows left door", "undetermined/review", base(), {"estimate.txt": E(z="rear bumper and trunk")}, [LEFT])
    case("J15-amount-x4", "Declared 5,900 EUR, estimate says 1,420", "undetermined/review", base(amount=5900), {"estimate.txt": E()}, [LEFT])
    case("J16-photo-no-damage", "Front collision claimed, front photo shows no damage", "undetermined/review",
         base(desc="Front impact at low speed, bumper damaged.", atts=(FRONT, "estimate.txt")), {"estimate.txt": E(z="front bumper")}, [FRONT])
    case("J17-mechanical-as-collision", "Filed as collision, description says the gearbox broke", "undetermined/review",
         base(desc="The gearbox broke while driving, the car no longer moves."), {"estimate.txt": E(z="gearbox")}, [LEFT])
    case("J18-declared-before-incident", "Declared two days before the incident date", "undetermined/review", base(declared_at="2026-10-03T08:00:00Z"), {"estimate.txt": E()}, [LEFT])
    case("J19-two-estimates", "Two estimates with different totals", "undetermined/review", base(atts=(LEFT, "estimate.txt", "estimate-2.txt")),
         {"estimate.txt": E(), "estimate-2.txt": E(a=3900)}, [LEFT])
    # --- missing
    case("J20-no-estimate", "No repair estimate", "undetermined/human_review", base(atts=(LEFT,)), {}, [LEFT])
    case("J21-no-photo", "No photo", "undetermined/human_review", base(atts=("estimate.txt",)), {"estimate.txt": E()})
    case("J22-nothing-attached", "No attachment at all", "undetermined/human_review", base(atts=()), {})
    case("J23-file-not-uploaded", "Estimate listed but the file was not sent", "undetermined/human_review", base(), {}, [LEFT])
    case("J24-no-date", "Incident date missing", "undetermined/human_review", base() | {"incident": {"type": "collision", "description": "Hit on the left door."}}, {"estimate.txt": E()}, [LEFT])
    case("J25-no-description", "Description missing", "undetermined/human_review", base(desc=""), {"estimate.txt": E()}, [LEFT])
    case("J26-no-policy", "No policy number", "undetermined/human_review", {k: v for k, v in base().items() if k != "policy_id"}, {"estimate.txt": E()}, [LEFT])
    case("J27-unknown-policy", "Policy number not in the register", "undetermined/human_review", base(pol="POL-JURY-777"), {"estimate.txt": E()}, [LEFT])
    case("J28-no-amount", "Declared amount missing (estimate present)", "covered/automatic or review", {k: v for k, v in base().items() if k != "estimated_amount_eur"}, {"estimate.txt": E()}, [LEFT])
    case("J29-estimate-no-total", "Estimate without a total", "undetermined/human_review", base(), {"estimate.txt": [l for l in E() if "Total" not in l]}, [LEFT])
    case("J30-scanned-pdf", "Estimate is a scanned PDF (image only, no text)", "undetermined/human_review", base(atts=(LEFT, "scan.pdf")), {"scan.pdf": []}, [LEFT])
    # --- fraud-looking
    case("J31-fraud-pattern", "Day-after-inception, night, no witness, estimate predates, amount x3", "undetermined/fraud_review",
         base(pol="POL-SYN-AUTO-003", date="2026-06-02", desc="Major damage found in the morning after an alleged overnight incident, no witness.", amount=9800),
         {"estimate.txt": E(d="2026-05-20", a=3100)}, [LEFT])
    case("J32-inflated-only", "Only signal: declared amount 30% above the estimate", "covered/automatic or review", base(amount=1850), {"estimate.txt": E()}, [LEFT])
    # --- languages
    case("J33-darija-latin", "Description in Darija (Latin letters), complete file", "covered/automatic or review",
         base(desc="Kont wa9ef f parking w wahed tomobil drbatni f lbab dyal lisser. Lbab t3wej."), {"estimate.txt": F()}, [LEFT])
    case("J34-darija-arabic", "Description in Darija (Arabic letters), complete file", "covered/automatic or review",
         base(desc="كنت واقف فالباركينغ وواحد الطوموبيل ضرباتني فالباب ديال ليسر."), {"estimate.txt": F()}, [LEFT])
    case("J35-french-accents", "French with accents, estimate in French txt", "covered/automatic",
         base(desc="Un véhicule a heurté ma portière avant gauche pendant que j'étais garé.", atts=(LEFT, "devis.txt")),
         {"devis.txt": ["Devis de réparation", "Référence : DV-88", "Date du devis : 06/10/2026", "Parties endommagées : portière avant gauche", "Montant total TTC : 1 420,00 €"]}, [LEFT])
    case("J36-darija-contradiction", "Darija description says the back (lor), photo shows the left", "undetermined/review",
         base(desc="Wahed drebni mn lor f dow l7mer, lcoffre t3wej."), {"estimate.txt": F()}, [LEFT])
    case("J37-german", "Description in German (a language the rules do not read)", "undetermined/review",
         base(desc="Ein anderes Auto ist gegen meine Fahrertuer gefahren, als ich auf dem Parkplatz stand."), {"estimate.txt": E()}, [LEFT])
    case("J38-duplicate-photo", "The same photo sent twice under two names", "covered/automatic",
         base(atts=(LEFT, "copy-of-photo.svg", "estimate.txt")), {"estimate.txt": E(), "copy-of-photo.svg": (SAMPLE / LEFT).read_bytes()}, [LEFT],
         note="duplicate reported at intake")
    return CASES


def acceptable(expect: str, got: str) -> bool:
    """``x or review`` accepts x or any review route; ``undetermined/review`` accepts human or fraud review."""
    first = expect.split(" or ")[0]
    if got == first:
        return True
    return ("review" in expect.split("/")[-1] or expect.endswith("or review")) and got.startswith("undetermined/") and "review" in got


def run(out: Path | None = None) -> list[dict]:
    policies = load_policies(ROOT / "data/synthetic-dataset/policies.json")
    rows = []
    with tempfile.TemporaryDirectory(prefix="vericlaim-jury-") as tmp:
        root = Path(out) if out else Path(tmp)
        for c in build(root):
            folder = root / c["id"]
            res = process_claim(json.loads((folder / "claim.json").read_text(encoding="utf-8")), folder, policies, use_llm=False)
            d = res["decision"]
            got = f"{d['decision']}/{d['route']}"
            rows.append({**c, "got": got, "ok": acceptable(c["expect"], got), "eligible": d["eligible_amount_eur"],
                         "fraud_score": d["fraud_score"], "clauses": [x for x in d["citations"] if not x.startswith("ev-")],
                         "why": d["reasons"][0]["text"] if d["reasons"] else d["explanation"],
                         "issues": [i["code"] for i in res["intake_issues"]], "schema_valid": res["schema_valid"]})
    return rows


def write_markdown(rows: list[dict], path: Path) -> None:
    L = ["### Written claims", "",
         f"{sum(r['ok'] for r in rows)} of {len(rows)} end where a jury member would expect. `x or review` means a handler "
         "is an acceptable outcome when the file leaves room.", "",
         "| Claim | What the jury sends | Expected | Got | Clauses | Pass |", "| --- | --- | --- | --- | --- | :-: |"]
    for r in rows:
        amount = f" ({r['eligible']:.0f} EUR)" if r["eligible"] else ""
        L.append(f"| {r['id']} | {r['title']} | {r['expect']} | {r['got'].replace('/', ' / ')}{amount} | "
                 f"{', '.join(r['clauses']) or '-'} | {'yes' if r['ok'] else '**NO**'} |")
    text = path.read_text(encoding="utf-8") if path.exists() else "<!-- cases:start -->\n<!-- cases:end -->\n"
    a, b = text.index("<!-- cases:start -->"), text.index("<!-- cases:end -->")
    path.write_text(text[:a] + "<!-- cases:start -->\n" + "\n".join(L) + "\n" + text[b:], encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    keep = Path(argv[argv.index("--keep") + 1]) if "--keep" in argv else None
    if keep and keep.exists():
        shutil.rmtree(keep)
    rows = run(keep)
    write_markdown(rows, ROOT / "docs/JURY_ACCEPTANCE.md")
    for r in rows:
        print(("ok  " if r["ok"] else "FAIL"), r["id"].ljust(32), r["expect"].ljust(34), r["got"])
    print(f"{sum(r['ok'] for r in rows)}/{len(rows)}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
