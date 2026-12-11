from vericlaim.agents.document_agent import _to_iso, _to_number, classify
from vericlaim.contract_rag import ContractIndex
from vericlaim.orchestrator import DEFAULT_CONTRACT
from vericlaim.zones import compatible, zones_in


def test_number_parsing():
    assert _to_number("1850") == 1850
    assert _to_number("1 850,00") == 1850
    assert _to_number("1,850.00") == 1850
    assert _to_number("1.850,50") == 1850.5


def test_date_parsing():
    assert _to_iso("2026-11-18") == "2026-11-18"
    assert _to_iso("18/11/2026") == "2026-11-18"
    assert _to_iso("31/02/2026") is None


def test_document_classification():
    assert classify("DEVIS DE REPARATION ...") == "repair_estimate"
    assert classify("hello world") == "other"


def test_zones():
    assert zones_in("aile avant gauche et portiere avant gauche") >= {"left", "side"}
    assert "front" in zones_in("Front impact at low speed.")
    assert not compatible({"front"}, {"rear"})
    assert compatible(set(), {"rear"})


def test_rag_retrieves_expected_clauses():
    idx = ContractIndex.from_file(str(DEFAULT_CONTRACT))
    assert idx.search("engine broke down, no accident")[0].clause_id == "C-02"
    assert idx.search("franchise deducted from repair amount")[0].clause_id == "C-05"
    assert idx.search("the claimant gave no photo of the damage")[0].clause_id == "C-03"
