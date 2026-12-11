"""Raster photos through the trained VehiDE detector.

Skipped unless the vision extras are installed, VERICLAIM_VISION_WEIGHTS points to trained
weights and the VehiDE validation images are present locally (they are never committed).
"""

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "data" / "vehide" / "yolo" / "images" / "val"
WEIGHTS = os.environ.get("VERICLAIM_VISION_WEIGHTS", str(ROOT / "runs/vehide/weights/best.pt"))

pytest.importorskip("ultralytics")
pytestmark = pytest.mark.skipif(not (Path(WEIGHTS).exists() and VAL.exists()),
                                reason="VehiDE weights or validation images not available")


def test_detector_finds_damage_on_vehide_photos(monkeypatch):
    from vericlaim.agents import image_agent
    from vericlaim.intake import Attachment

    monkeypatch.setenv("VERICLAIM_VISION_WEIGHTS", WEIGHTS)
    photos = sorted(VAL.glob("*.jpg"))[:20]
    results = [image_agent.analyse_raster(Attachment(path=p, kind="image")) for p in photos]
    assert all(r["analyser"] == "yolo-vehide" for r in results if r.get("quality") == "ok")
    detected = sum(bool(r.get("damage_detected")) for r in results)
    assert detected >= 14, f"damage found on only {detected}/20 damaged photos"
    # a photo with no detection must never be reported as "no damage"
    assert all(r.get("inconclusive") for r in results
               if r.get("quality") == "ok" and not r.get("damage_detected"))


def test_photo_without_detection_goes_to_human_review(monkeypatch, tmp_path):
    """A sharp photo with nothing to detect is inconclusive: human review, no fraud signal."""
    import json

    import numpy as np
    from PIL import Image

    from vericlaim.orchestrator import process_claim

    monkeypatch.setenv("VERICLAIM_VISION_WEIGHTS", WEIGHTS)
    src = ROOT / "data" / "sample-claim"
    claim = json.loads((src / "claim.json").read_text(encoding="utf-8"))
    g = np.tile(np.linspace(40, 200, 640, dtype="uint8"), (480, 1))  # sharp but damage-free pattern
    g = np.stack([g, g, g], -1)
    g[::16], g[:, ::16] = 0, 255
    Image.fromarray(g).save(tmp_path / "photo.png")
    (tmp_path / "repair-estimate.txt").write_text((src / "repair-estimate.txt").read_text(encoding="utf-8"),
                                                  encoding="utf-8")
    claim["attachments"] = ["photo.png", "repair-estimate.txt"]
    res = process_claim(claim, tmp_path, use_llm=False)
    assert res["decision"]["route"] == "human_review"
    assert any(e["attributes"].get("kind") == "image_inconclusive" for e in res["evidence_store"]["evidences"])
    assert not any("photo" in s.lower() and "damage" in s.lower() for s in res["decision"]["fraud_signals"])
