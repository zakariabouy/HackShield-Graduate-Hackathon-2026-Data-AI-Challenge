"""CLI.

  python -m vericlaim run CLM-SYN-001            # one synthetic case
  python -m vericlaim run --all                  # the 4 synthetic cases
  python -m vericlaim run --claim path/claim.json [--policies p.json]
  python -m vericlaim eval                       # full evaluation (see eval/)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .orchestrator import DEFAULT_POLICIES, ROOT, process_claim
from .intake import load_policies, safe_name

SYN = ROOT / "data/synthetic-dataset"


def _load_dotenv() -> None:
    import os

    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                if v.strip():
                    os.environ.setdefault(k.strip(), v.strip())


def main(argv=None) -> int:
    _load_dotenv()
    ap = argparse.ArgumentParser(prog="vericlaim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("claim_id", nargs="?")
    r.add_argument("--all", action="store_true")
    r.add_argument("--claim", type=Path, help="path to a claim.json (sample-claim format or synthetic entry)")
    r.add_argument("--policies", type=Path, default=DEFAULT_POLICIES)
    r.add_argument("--out", type=Path, default=ROOT / "results")
    r.add_argument("--no-llm", action="store_true")
    r.add_argument("--full", action="store_true", help="print the full output (evidence store, trace, letter)")
    e = sub.add_parser("eval")
    e.add_argument("--regenerate", action="store_true")
    e.add_argument("--no-llm", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "eval":
        sys.path.insert(0, str(ROOT))
        from eval.run_eval import main as eval_main

        return eval_main(regenerate=args.regenerate, use_llm=not args.no_llm)

    policies = load_policies(args.policies)
    jobs = []
    if args.claim:
        if not args.claim.is_file():
            ap.error(f"claim file not found: {args.claim}")
        try:
            raw = json.loads(args.claim.read_text(encoding="utf-8", errors="replace"))
        except (ValueError, RecursionError) as exc:
            # Not JSON: still produce a record, routed to a human, instead of a stack trace.
            print(f"warning: {args.claim.name} is not valid JSON ({type(exc).__name__})", file=sys.stderr)
            raw = None
        jobs.append((raw, args.claim.parent))
    else:
        claims = json.loads((SYN / "claims.json").read_text(encoding="utf-8"))
        wanted = None if args.all else {args.claim_id}
        jobs += [(c, SYN) for c in claims if wanted is None or c["claim_id"] in wanted]
    if not jobs:
        ap.error("no claim selected")
    args.out.mkdir(parents=True, exist_ok=True)
    for raw, base in jobs:
        res = process_claim(raw, base, policies, use_llm=not args.no_llm)
        cid = safe_name(res["decision"]["claim_id"])  # never a path: the id comes from the claim file
        (args.out / f"{cid}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res if args.full else res["decision"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
