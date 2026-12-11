"""Fresh claims a jury member could write (eval/jury_acceptance.py), and the fixes they led to."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from conftest import SYN
from eval import jury_acceptance
from vericlaim.agents import document_agent, image_agent
from vericlaim.intake import Attachment
from vericlaim.orchestrator import process_claim
from vericlaim.schemas import EvidenceStore
from vericlaim.zones import darija_zones, language_read

SAMPLE = SYN.parent / "sample-claim"


@pytest.fixture(scope="module")
def rows():
    return jury_acceptance.run()


def test_every_jury_claim_ends_where_expected(rows):
    assert len(rows) >= 38
    bad = {r["id"]: (r["expect"], r["got"]) for r in rows if not r["ok"] or not r["schema_valid"]}
    assert not bad, bad


def test_nothing_doubtful_is_paid(rows):
    by = {r["id"].split("-")[0]: r for r in rows}
    for n in range(12, 31):                      # contradictions and missing pieces
        r = by[f"J{n:02d}"]
        if r["id"] != "J28-no-amount":           # the declared amount is optional when an estimate is there
            assert r["got"].startswith("undetermined/"), r["id"]
    assert by["J31"]["got"] == "undetermined/fraud_review" and by["J31"]["fraud_score"] >= 0.6


def test_clean_claims_are_paid_the_estimate_minus_the_deductible(rows):
    by = {r["id"]: r for r in rows}
    assert by["J01-clean-en"]["eligible"] == by["J02-clean-fr-pdf"]["eligible"] == 1120.0
    assert by["J03-garage-layout-pdf"]["eligible"] == 1164.0     # "Net a payer TTC 1 464,00" minus 300
    assert by["J04-embedded-policy"]["eligible"] == 1220.0
    assert "duplicate_attachment" in by["J38-duplicate-photo"]["issues"]


@pytest.fixture
def case(syn_claims, tmp_path):
    for f in SAMPLE.iterdir():
        shutil.copy(f, tmp_path / f.name)
    claim = copy.deepcopy(syn_claims["CLM-SYN-001"])
    claim["attachments"] = [a.replace("../sample-claim/", "") for a in claim["attachments"]]
    return claim, tmp_path


def test_two_estimates_with_different_totals_go_to_a_handler(case, policies):
    claim, folder = case
    text = (folder / "repair-estimate.txt").read_text(encoding="utf-8")
    (folder / "second-estimate.txt").write_text(text.replace("1850", "3900"), encoding="utf-8")
    claim["attachments"].append("second-estimate.txt")
    d = process_claim(claim, folder, policies, use_llm=False)["decision"]
    assert (d["decision"], d["route"]) == ("undetermined", "human_review")
    assert "1850 EUR, 3900 EUR" in d["explanation"]
    # The same estimate sent twice is not a conflict.
    (folder / "second-estimate.txt").write_text(text, encoding="utf-8")
    assert process_claim(claim, folder, policies, use_llm=False)["decision"]["decision"] == "covered"


@pytest.mark.parametrize("text, zones", [
    ("Wahed drebni mn lor f dow l7mer, lcoffre t3wej.", {"rear"}),
    ("Kont wa9ef f parking w wahed tomobil drbatni f lbab dyal lisser.", {"left", "side"}),
    ("ضربني من اللور", {"rear"}),
    ("Lateral impact while parking.", set()),                 # French and English stay with the main lexicon
    ("Le garage a remplace la porte, bab el oued.", {"side"}),
])
def test_darija_zone_words(text, zones):
    assert darija_zones(text) == zones


def test_a_darija_description_that_contradicts_the_photo_is_caught(case, policies):
    claim, folder = case
    claim["incident"]["description"] = "Wahed drebni mn lor f dow l7mer, lcoffre t3wej."
    d = process_claim(claim, folder, policies, use_llm=False)["decision"]
    assert d["route"] == "human_review" and "rear" in d["explanation"]


def test_an_unread_language_is_not_paid_blind(case, policies):
    claim, folder = case
    assert language_read("Lateral impact while parking.") and language_read("Choc lateral gauche en stationnement.")
    assert language_read("Vol.") and not language_read("Ein anderes Auto ist gegen meine Fahrertuer gefahren, als ich parkte.")
    claim["incident"]["description"] = "Ein anderes Auto ist gegen meine Fahrertuer gefahren, als ich auf dem Parkplatz stand."
    d = process_claim(claim, folder, policies, use_llm=False)["decision"]
    assert d["route"] == "human_review" and "does not read" in d["explanation"]


@pytest.mark.parametrize("line, amount", [
    ("Net a payer TTC                   1 464,00 EUR", 1464.0), ("Net à payer : 2.340,50 €", 2340.5),
    ("Total à payer TTC: 980 EUR", 980.0), ("Amount payable: 1,250.00 EUR", 1250.0), ("Balance due 640 EUR", 640.0),
])
def test_invoice_total_labels(tmp_path, line, amount):
    path = tmp_path / "devis.txt"
    path.write_text(f"DEVIS DE REPARATION\nGarage Atlas\nTotal HT 100,00\n{line}\nFait le 6 octobre 2026\n", encoding="utf-8")
    store = EvidenceStore(claim_id="T")
    document_agent.analyse_document(Attachment(path=path, kind="document"), store)
    assert store.find("document_amount")[0].attributes["amount_eur"] == amount
    assert store.find("document_date")[0].attributes["date"] == "2026-10-06"


def test_unlabelled_dates(tmp_path):
    assert [d for d, _ in document_agent.free_dates("Fait a Rabat, le 1er mars 2026. Issued March 3, 2026 and 04/03/2026.")] == \
        ["2026-03-01", "2026-03-03", "2026-03-04"]
    path = tmp_path / "devis.txt"       # two different dates and no label: none is chosen
    path.write_text("DEVIS DE REPARATION\nCommande du 2 mars 2026, livraison le 9 mars 2026\nTotal TTC: 500 EUR\n", encoding="utf-8")
    store = EvidenceStore(claim_id="T")
    document_agent.analyse_document(Attachment(path=path, kind="document"), store)
    assert not store.find("document_date")


def test_a_weak_detection_is_reported_as_a_doubt(tmp_path, monkeypatch):
    from PIL import Image

    path = tmp_path / "photo.jpg"
    Image.effect_noise((320, 240), 60).convert("RGB").save(path)

    def detection(conf):
        return lambda att: {"quality": "ok", "width": 320, "height": 240, "blur_var": 99.0, "model": "best.pt",
                            "damage_detected": True, "detections": [{"type": "dent", "conf": conf}], "severity": "severe",
                            "confidence": conf, "zones": [], "analyser": "yolo-vehide"}
    for conf, words in ((0.28, "unsure"), (0.81, "shows severe damage")):
        monkeypatch.setattr(image_agent, "analyse_raster", detection(conf))
        store = EvidenceStore(claim_id="T")
        image_agent.analyse_image(Attachment(path=path, kind="image"), store)
        assert words in store.find("image_damage")[0].claim


def test_the_form_and_upload_helpers_of_the_app_exist():
    source = (SYN.parent.parent / "app/streamlit_app.py").read_text(encoding="utf-8")
    assert "def new_claim_form" in source and 'load_policies(SYN / "policies.json")          # the official register' in source
    assert json.loads((SYN / "policies.json").read_text(encoding="utf-8"))
