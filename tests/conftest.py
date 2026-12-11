import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SYN = ROOT / "data/synthetic-dataset"


@pytest.fixture(scope="session")
def syn_claims():
    return {c["claim_id"]: c for c in json.loads((SYN / "claims.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="session")
def syn_expected():
    return {e["claim_id"]: e for e in json.loads((SYN / "expected-results.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="session")
def policies():
    from vericlaim.intake import load_policies

    return load_policies(SYN / "policies.json")
