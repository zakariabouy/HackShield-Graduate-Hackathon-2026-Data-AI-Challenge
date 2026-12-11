"""The damage map of the demo colours a zone only from evidence that names that zone."""
from app import car_diagram


def _ev(eid, kind, zones=None, source="form", **attrs):
    a = {"kind": kind, **attrs}
    if zones is not None:
        a["zones"] = zones
    return {"evidence_id": eid, "source_type": source, "source_ref": eid, "claim": eid, "confidence": 0.9, "attributes": a}


def test_a_real_photo_without_a_zone_never_colours_the_car():
    # The official claim 1 with its drawing replaced by a real photo: the declaration and the estimate
    # name the left side, the detector finds damage but gives no zone.
    texts = [_ev("ev-form-description", "description", ["side"]),
             _ev("ev-pdf-zone", "document_zone", ["left", "side"], source="pdf", file="repair-estimate.txt")]
    photo = _ev("ev-image-photo-damage", "image_damage", [], source="image", file="photo-01.jpg", damage_detected=True,
                severity="minor", detections=[{"type": "dent", "conf": 0.61, "bbox": [10, 10, 80, 60]}])
    d = car_diagram.build({"evidences": texts + [photo], "consistency": {"issues": []}}, lambda name: None)
    assert [u["id"] for u in d["unplaced"]] == ["ev-image-photo-damage"] and d["unplaced_damage"] == 1
    assert d["parts"]["left"]["status"] == "mentioned"                    # from the texts, not from the photo
    assert all(p["status"] != "damage" for p in d["parts"].values())      # no zone is coloured as photographed damage
    assert all(s["kind"] != "image_damage" for p in d["parts"].values() for s in p["sources"])
    assert d["first"] == "unplaced"                                       # the photo opens first, not the left side
    assert "note" in d["parts"]["left"]["sources"][0]                     # the bare "side" says why it is on the left

    # A photo the detector could not assess is listed too, and is not read as "no damage".
    blank = _ev("ev-image-photo-inconclusive", "image_inconclusive", source="image", file="photo-02.jpg")
    d = car_diagram.build({"evidences": [blank], "consistency": {"issues": []}}, lambda name: None)
    assert d["first"] == "unplaced" and d["unplaced"][0]["damage"] is None
    assert all(p["status"] == "none" for p in d["parts"].values())

    # A photo that does name its zone colours that zone and nothing else.
    drawn = _ev("ev-image-rear-damage", "image_damage", ["rear"], source="image", file="rear.svg", damage_detected=True)
    d = car_diagram.build({"evidences": [drawn], "consistency": {"issues": []}}, lambda name: None)
    assert {p for p, v in d["parts"].items() if v["status"] != "none"} == {"rear"} and d["first"] == "rear"
    # A synthetic drawing is the same outline for every zone: its description is quoted, the drawing is not shown.
    shown = d["parts"]["rear"]["sources"][0]
    assert "synthetic" in shown and "image" not in shown


def test_a_side_said_in_the_statement_opens_the_map_and_shows_the_disagreement():
    """The live demo: the photo and the estimate show the left side, the claimant says the right side."""
    evs = [_ev("ev-form-description", "description", ["side"]),
           _ev("ev-pdf-zone", "document_zone", ["left", "side"], source="pdf", file="repair-estimate.txt"),
           _ev("ev-image-left", "image_damage", ["left", "side"], source="image", file="left.svg", damage_detected=True),
           _ev("ev-audio-zone", "audio_zone", ["right", "side"], source="audio")]
    issue = {"code": "zone_mismatch_statement_evidence", "description": "right vs left",
             "evidence_ids": ["ev-audio-zone", "ev-pdf-zone", "ev-image-left"]}
    d = car_diagram.build({"evidences": evs, "consistency": {"issues": [issue]}}, lambda name: None)
    assert d["parts"]["left"]["status"] == d["parts"]["right"]["status"] == "mismatch"
    assert d["first"] == "right"                                          # what the claimant said opens first
