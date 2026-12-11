"""The hosted demo has no speech model: it replays recorded transcripts for the test recordings."""
import json

import pytest

from conftest import ROOT, SYN
from vericlaim.agents import audio_agent
from vericlaim.intake import load_policies
from vericlaim.orchestrator import process_claim

AUDIO = ROOT / "data" / "audio-claims"


@pytest.fixture
def replay(monkeypatch):
    from app import audio_replay

    monkeypatch.setattr(audio_replay, "_real_backend", lambda: "none")
    monkeypatch.setattr(audio_agent, "analyse_audio", audio_replay.analyse_audio)
    return audio_replay


def test_replay_reproduces_the_recorded_routes(replay):
    policies = load_policies(SYN / "policies.json")
    recorded = replay._recorded()
    assert len(recorded) == 11
    for claim in json.loads((AUDIO / "claims.json").read_text(encoding="utf-8")):
        res = process_claim(claim, AUDIO, policies, use_llm=False)
        d = res["decision"]
        assert f"{d['decision']}/{d['route']}" == recorded[claim["claim_id"]]["predicted"], claim["claim_id"]
        # the same audio evidence as on the team's machine, including the facts read from the Darija statement
        audio = [e["evidence_id"] for e in res["evidence_store_full"]["evidences"] if e["source_type"] == "audio"]
        assert audio == recorded[claim["claim_id"]]["audio_evidence"], claim["claim_id"]


def test_replay_never_covers_an_unknown_recording(replay, tmp_path):
    other = tmp_path / "AUD-003-statement.m4a"
    other.write_bytes(b"not the committed recording")
    assert replay._case_for(other) is None
