"""Build the PDF report: docs/report/report.tex -> deliverables/VeriClaim_Outliers_Report.pdf

The report is a LaTeX article. Team names and emails are NOT stored in git: put them in
docs/report/team.local.md (git-ignored) as a Markdown table with the columns
Team | Member | Academic email | ... ; the first three columns become the table that opens
the report.

Needs a LaTeX distribution with pdflatex (MiKTeX or TeX Live).

    python docs/report/build_report.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT_DIR = ROOT / "deliverables"
BUILD = OUT_DIR / "build"
PDF = OUT_DIR / "VeriClaim_Outliers_Report.pdf"
FIGURES = {"fig-fraud.png": ROOT / "results" / "fraud_score_distribution.png",
           "fig-ui.png": HERE / "fig-ui.png"}


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s.replace("**", "")


def team_table() -> str | None:
    """LaTeX table from team.local.md: team name as registered, members, academic emails, GitHub accounts."""
    src = HERE / "team.local.md"
    if not src.exists():
        return None
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in src.read_text(encoding="utf-8").splitlines() if line.strip().startswith("|")]
    rows = [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]
    team = next((r[0] for r in rows if r[0]), "").replace("**", "")
    body = []
    for i, r in enumerate(rows):
        first = rf"\multirow{{{len(rows)}}}{{*}}{{\textbf{{{_tex(team)}}}}}" if i == 0 else ""
        github = rf"\texttt{{{_tex(r[4])}}}" if len(r) > 4 else ""
        body.append(f"{first} & {_tex(r[1])} & \\texttt{{{_tex(r[2])}}} & {github} \\\\")
    return "\n".join([
        r"\begin{center}\small", r"\begin{tabular}{@{}l l l l@{}}", r"\toprule",
        r"Team name (as registered) & Group member & Email & GitHub \\", r"\midrule", *body,
        r"\bottomrule", r"\end{tabular}", r"\end{center}", ""])


def main() -> int:
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        print("pdflatex not found: install MiKTeX or TeX Live.")
        return 1
    BUILD.mkdir(parents=True, exist_ok=True)
    tex = (HERE / "report.tex").read_text(encoding="utf-8")
    tex = tex.replace(r"\usepackage{booktabs}", "\\usepackage{booktabs}\n\\usepackage{multirow}")
    (BUILD / "report.tex").write_text(tex, encoding="utf-8")
    table = team_table()
    target = BUILD / "team.local.tex"
    if table:
        target.write_text(table, encoding="utf-8")
    else:
        target.unlink(missing_ok=True)
        print("warning: docs/report/team.local.md missing, the team table will be absent")
    for name, src in FIGURES.items():
        shutil.copyfile(src, BUILD / name)
    for _ in range(2):  # twice, for cross-references
        run = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
                             cwd=BUILD, capture_output=True, text=True, errors="replace")
        if run.returncode != 0:
            print(run.stdout[-3000:])
            return run.returncode
    shutil.copyfile(BUILD / "report.pdf", PDF)
    warnings = [l for l in run.stdout.splitlines() if "Overfull" in l or "undefined" in l.lower()]
    print(f"wrote {PDF}" + (f" ({len(warnings)} layout warnings)" if warnings else ""))
    for w in warnings[:15]:
        print("  ", w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
