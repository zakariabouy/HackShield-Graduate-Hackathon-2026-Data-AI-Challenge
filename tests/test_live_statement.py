"""The demo's recorded statements: one added live to a claim, and the team's real recordings.

No speech model is needed: transcripts are injected as in tests/test_audio.py.
"""

import json

import pytest

from app import live_statement
from tests.test_audio import WHISPER_ON_DARIJA, fake_transcript
from vericlaim.agents import audio_agent
from vericlaim.intake import load_policies
from vericlaim.orchestrator import process_claim

ROOT = live_statement.ROOT
POLICIES = load_policies(ROOT / "data/synthetic-dataset/policies.json")
RECORDING = (ROOT / "data/audio-claims/files/AUD-001-statement.m4a").read_bytes()


def kinds(res):
    return {e["attributes"].get("kind") for e in res["evidence_store_full"]["evidences"]}


def test_declaration_is_the_written_claim_behind_the_scripts():
    c = live_statement.declaration()
    assert c["claim_id"] == "CLM-DAR-001" and c["estimated_amount_mad"] == 18500
    assert c["incident"]["date"] == "2026-11-17"
    assert not any(live_statement.is_audio(a) for a in c["attachments"])


def test_attach_copies_the_files_and_replaces_any_recording():
    claim = json.loads((ROOT / "data/audio-claims/claims.json").read_text(encoding="utf-8"))[2]  # AUD-003
    out, folder = live_statement.attach(claim, live_statement.AUDIO, RECORDING, "m4a")
    assert out["claim_id"] == "AUD-003-LIVE"
    assert out["attachments"] == ["damage-left-side.svg", "repair-estimate.txt", "statement-live.m4a"]
    assert all((folder / a).is_file() for a in out["attachments"])
    assert claim["attachments"][-1] == "files/AUD-003-statement.m4a"  # the original is untouched
    again, folder2 = live_statement.attach(claim, live_statement.AUDIO, RECORDING, ".m4a")
    assert folder2 == folder and again == out  # a Streamlit rerun reuses the same files


def test_without_a_speech_model_the_live_statement_is_recorded_as_not_analysed(monkeypatch):
    """Same rule as AUD-009 and AUD-010: an optional recording that cannot be read does not block the claim."""
    monkeypatch.setenv("VERICLAIM_AUDIO_BACKEND", "none")
    claim, base = live_statement.attach(live_statement.declaration(), live_statement.AUDIO, RECORDING, ".m4a")
    res = process_claim(claim, base, POLICIES, use_llm=False)
    assert "audio_unanalysed" in kinds(res)
    assert res["decision"]["decision"] == "covered"


@pytest.mark.parametrize("sid,route", [("S1-A", "automatic"), ("S2-A", "fraud_review"), ("S5-A", "human_review")])
def test_a_live_darija_statement_changes_the_decision(monkeypatch, sid, route):
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS[sid][0])
    claim, base = live_statement.attach(live_statement.declaration(), live_statement.AUDIO, RECORDING, ".wav")
    res = process_claim(claim, base, POLICIES, use_llm=False)
    assert res["decision"]["route"] == route


def test_real_recordings_become_claims_with_their_expected_route(tmp_path):
    (tmp_path / "DAR-S2-A-spk01-quiet.m4a").write_bytes(RECORDING)
    (tmp_path / "voice-note.ogg").write_bytes(b"x")
    (tmp_path / "manifest.csv").write_text("file,scenario\n", encoding="utf-8")
    cases = live_statement.real_cases(POLICIES, tmp_path)
    assert len(cases) == 2
    label, (claim, base, _) = next((k, v) for k, v in cases.items() if k.startswith("DAR-S2"))
    assert label == "DAR-S2-A-spk01-quiet · different date · expected fraud review"
    assert (base / claim["attachments"][-1]).resolve() == (tmp_path / "DAR-S2-A-spk01-quiet.m4a").resolve()
    assert claim["estimated_amount_mad"] == 18500
    info = live_statement.expected_for(claim)
    assert (info["scenario"], info["variant"], info["expected_route"]) == ("S2", "Darija", "fraud_review")
    assert any("scenario unknown" in k for k in cases)
    assert live_statement.expected_for(live_statement.declaration()) == {}


def test_a_real_recording_runs_through_the_pipeline(monkeypatch, tmp_path):
    from tests.test_darija import SCRIPTS

    (tmp_path / "DAR-S2-A-spk01-quiet.m4a").write_bytes(RECORDING)
    # The recordings folder of this test is outside the repository's data folder: allow it explicitly.
    monkeypatch.setenv("VERICLAIM_ATTACHMENT_ROOTS", str(tmp_path))
    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS["S2-A"][0])
    (claim, base, policies), = live_statement.real_cases(POLICIES, tmp_path).values()
    assert process_claim(claim, base, policies, use_llm=False)["decision"]["route"] == "fraud_review"


def test_transcript_cache_runs_the_model_once_per_file(tmp_path):
    calls = []

    def model(path, *rest):
        calls.append(path)
        return {"text": "bonjour", "segments": [{"text": "bonjour"}]}

    f = tmp_path / "a.wav"
    f.write_bytes(b"one")
    cached = live_statement.cached(model)
    first = cached(str(f))
    first["text"] = "changed by the caller"
    assert cached(str(f))["text"] == "bonjour" and len(calls) == 1
    cached(str(f), "other-model")
    assert len(calls) == 2
    f.write_bytes(b"two, longer")  # new content: transcribed again
    cached(str(f))
    assert len(calls) == 3


def test_install_wraps_the_speech_calls_once(monkeypatch):
    monkeypatch.setattr(audio_agent, "transcribe", audio_agent.transcribe)
    monkeypatch.setattr(audio_agent, "darija_transcribe", audio_agent.darija_transcribe)
    live_statement.install_transcript_cache()
    wrapped = audio_agent.transcribe
    live_statement.install_transcript_cache()
    assert audio_agent.transcribe is wrapped and hasattr(wrapped, "__wrapped__")
    assert not hasattr(wrapped.__wrapped__, "__wrapped__")


RIGHT_SIDE = ("نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا كنركن فالباركينغ، ضربت فواحد البوطو بالجنب ليمن. "
              "الباب ليمن تفعّص. الدوفي تمنطاش ألف وخمسمية درهم.")


@pytest.mark.parametrize("text,route,codes", [
    (RIGHT_SIDE, "human_review", {"zone_mismatch_statement_evidence"}),   # photo and estimate show the left side
    ("S3-A", "human_review", {"zone_mismatch_form_audio"}),               # rear: the form check already fires
    ("S1-A", "automatic", set()),                                         # left, as the photo and the estimate
])
def test_the_spoken_zone_is_checked_against_the_photo_and_the_estimate(monkeypatch, text, route, codes):
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS.get(text, (text,))[0])
    claim, base = live_statement.attach(live_statement.declaration(), live_statement.AUDIO, RECORDING, ".wav")
    res = process_claim(claim, base, POLICIES, use_llm=False)
    issues = [i for i in res["evidence_store_full"]["consistency"]["issues"] if i["code"].startswith("zone_mismatch")]
    assert (res["decision"]["route"], {i["code"] for i in issues}) == (route, codes)
    if text == RIGHT_SIDE:  # the handler reads it in the app, under "Why this decision"
        assert issues[0]["description"] == ("The recorded statement places the damage on the right side, but the repair "
                                            "estimate shows the left side and the photos show the left side.")
