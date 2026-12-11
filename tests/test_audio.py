"""Audio agent: fact extraction, quality gate, cross-checks with the written declaration.

Most tests inject a transcript, so they need no speech model and run on any OS. The last group
transcribes the committed recordings and is skipped unless an audio backend and the
large-v3-turbo weights are available locally.
"""

import json
from pathlib import Path

import jsonschema
import pytest

from vericlaim.agents import audio_agent
from vericlaim.orchestrator import SCHEMA, process_claim

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "audio-claims"
CLAIMS = {c["claim_id"]: c for c in json.loads((DATA / "claims.json").read_text(encoding="utf-8"))}
EXPECTED = {e["claim_id"]: e for e in json.loads((DATA / "expected-results.json").read_text(encoding="utf-8"))}


def seg(text, start=0.0, end=3.0, logprob=-0.1, no_speech=0.01, compression=1.3):
    return {"start": start, "end": end, "text": text, "avg_logprob": logprob,
            "no_speech_prob": no_speech, "compression_ratio": compression}


def fake_transcript(monkeypatch, *texts, logprob=-0.1, language="fr", darija=None, darija_tokens=None):
    """Inject a Whisper transcript and, with ``darija``, what the Darija model would output.
    Without ``darija`` the Darija model is absent, so no test depends on a 4 GB download."""
    segments = [seg(t, 3.0 * i, 3.0 * i + 3.0, logprob) for i, t in enumerate(texts)]
    monkeypatch.setattr(audio_agent, "backend", lambda: "mlx")
    monkeypatch.setattr(audio_agent, "transcribe", lambda path: {
        "backend": "fake", "model": "fake", "language": language, "duration": 3.0 * len(texts), "segments": segments})
    calls = []
    monkeypatch.setattr(audio_agent, "darija_model", lambda: "fake-darija" if darija is not None else None)

    def fake_darija(path, model):
        calls.append(path)
        return {"text": darija, "tokens": darija_tokens or 40, "max_tokens": 200}
    monkeypatch.setattr(audio_agent, "darija_transcribe", fake_darija)
    return calls


def run(claim_id="AUD-001"):
    res = process_claim(CLAIMS[claim_id], DATA, use_llm=False)
    jsonschema.validate(res["evidence_store"], SCHEMA)
    return res


CONSISTENT = ("Le 17 novembre 2026, pendant une manœuvre de stationnement, j'ai heurté un poteau "
              "avec le côté gauche de ma voiture.", "Le garage m'a fait un devis de 1850 euros.")


# ----------------------------------------------------------------------------- extraction

def test_extracts_date_type_zone_amount_with_time_span():
    facts = audio_agent.extract_facts([seg(CONSISTENT[0], 0, 4), seg(CONSISTENT[1], 4, 7)])
    assert facts["date"]["date"] == "2026-11-17" and (facts["date"]["t_start"], facts["date"]["t_end"]) == (0, 4)
    assert facts["type"]["incident_type"] == "collision"
    assert {"left", "side"} <= set(facts["zone"]["zones"])
    assert facts["amount"]["amount_eur"] == 1850 and facts["amount"]["segment"] == 1


@pytest.mark.parametrize("text,iso", [
    ("On November 17th, 2026, I hit a post.", "2026-11-17"),
    ("le 1er mars 2026 au matin", "2026-03-01"),
    ("c'était le 17/11/2026", "2026-11-17"),
])
def test_date_formats(text, iso):
    assert audio_agent.extract_facts([seg(text)])["date"]["date"] == iso


@pytest.mark.parametrize("text,amount", [
    ("un devis de 1 850 €", 1850), ("The garage quoted €1,850.", 1850), ("1.850 euros", 1850),
    ("Le 17 novembre 2026, 1850 euros", 1850),  # the year must not be glued to the amount
])
def test_amount_formats(text, amount):
    assert audio_agent.extract_facts([seg(text)])["amount"]["amount_eur"] == amount


def test_negated_collision_is_not_a_collision():
    facts = audio_agent.extract_facts([seg("Le moteur est tombé en panne, il n'y a pas eu de choc.")])
    assert facts["type"]["incident_type"] == "mechanical_failure"


def test_a_date_about_the_estimate_is_not_the_incident_date():
    facts = audio_agent.extract_facts([seg("Le devis est daté du 20 novembre 2026."), seg("C'est arrivé le 17 novembre 2026.")])
    assert facts["date"]["date"] == "2026-11-17"


def test_quality_gate_drops_known_whisper_hallucinations_and_loops():
    kept, dropped = audio_agent.usable_segments({"segments": [
        seg("Sous-titres réalisés par la communauté d'Amara.org"),
        seg("merci merci merci merci", compression=3.1),
        seg("", no_speech=0.9),
        seg("J'ai heurté un poteau.")]})
    assert [s["text"] for s in kept] == ["J'ai heurté un poteau."]
    assert sorted(d["dropped"] for d in dropped) == ["empty", "known_hallucination", "repetition"]


# ----------------------------------------------------------------------------- pipeline

def test_consistent_statement_is_cited_and_claim_covered(monkeypatch):
    fake_transcript(monkeypatch, *CONSISTENT)
    d = run()["decision"]
    assert (d["decision"], d["route"]) == ("covered", "automatic")
    assert "ev-audio-aud-001-statement-incident-date" in d["citations"]
    assert any(r["code"] == "observation" and "recorded statement agrees" in r["text"] for r in d["reasons"])


def test_reliable_date_contradiction_goes_to_fraud_review(monkeypatch):
    fake_transcript(monkeypatch, CONSISTENT[0].replace("17", "24"), CONSISTENT[1])
    d = run()["decision"]
    assert d["route"] == "fraud_review" and d["decision"] == "undetermined"
    assert any("recorded statement" in s for s in d["fraud_signals"])
    assert "ev-audio-aud-001-statement-incident-date" in d["citations"]


def test_unreliable_transcript_never_triggers_fraud_review(monkeypatch):
    """Same contradiction, but the transcript confidence is below AUDIO_CONFIDENT: human review only."""
    fake_transcript(monkeypatch, CONSISTENT[0].replace("17", "24"), CONSISTENT[1], logprob=-0.5)
    d = run()["decision"]
    assert d["route"] == "human_review"
    assert not any("recorded statement" in s for s in d["fraud_signals"])


def test_statement_describing_a_breakdown_goes_to_fraud_review(monkeypatch):
    fake_transcript(monkeypatch, "Le 17 novembre 2026 ma voiture est tombée en panne, il n'y a pas eu de choc.")
    assert run()["decision"]["route"] == "fraud_review"


def test_zone_contradiction_goes_to_human_review(monkeypatch):
    fake_transcript(monkeypatch, "Le 17 novembre 2026 j'ai heurté un poteau en reculant.",
                    "C'est le pare-chocs arrière qui est abîmé.")
    d = run()["decision"]
    assert d["route"] == "human_review"
    assert "ev-audio-aud-001-statement-zone" in d["citations"]


def test_silence_hallucination_is_unreadable_and_does_not_block(monkeypatch):
    fake_transcript(monkeypatch, "Sous-titres réalisés par la communauté d'Amara.org")
    res = run()
    assert any(e["attributes"]["kind"] == "audio_unreadable" for e in res["evidence_store"]["evidences"])
    assert res["decision"]["route"] == "automatic"
    assert any(s["step"] == "audio_agent" and s["status"] == "low_quality" for s in res["trace"])


DARIJA = ("السلام عليكم بغيت نصرح بواحد الحادثة نهار سبعطاش نونبر ألفين وستة وعشرين ضربت فواحد البوطو "
          "بالجنب الليسر ديال الطوموبيل الگاراج عطاني دوفي ديال تمنطاش ألف وخمسمية درهم")


def _unchecked(res):
    return [e for e in res["evidence_store"]["evidences"] if e["attributes"].get("kind") == "audio_unparsed"]


def test_darija_statement_is_flagged_and_sent_to_a_human(monkeypatch):
    """A statement the extractor cannot read must never pass silently: a handler listens to it."""
    fake_transcript(monkeypatch, DARIJA, language="ar")
    res = run()
    d = res["decision"]
    assert len(_unchecked(res)) == 1 and "Darija" in _unchecked(res)[0]["claim"]
    assert (d["decision"], d["route"]) == ("undetermined", "human_review")
    assert "ev-audio-aud-001-statement-not-checked" in d["citations"]
    assert not any("recorded statement" in s for s in d["fraud_signals"])  # not understood is not fraud
    assert any(s["step"] == "audio_agent" and s["status"] == "extraction_failed" for s in res["trace"])
    # the Arabic transcript is still kept for the handler
    assert any(e["attributes"].get("kind") == "audio_transcript" for e in res["evidence_store"]["evidences"])


def test_darija_mixed_with_french_detected_as_french_is_still_flagged(monkeypatch):
    fake_transcript(monkeypatch, "نهار 17 novembre 2026 كنت كنمانوفري فالparking وضربت un poteau بالcôté gauche "
                    "ديال الطوموبيل والgarage عطاني un devis ديال 18500 درهم", language="fr")
    res = run()
    assert _unchecked(res) and "Darija" in _unchecked(res)[0]["claim"]
    assert res["decision"]["route"] == "human_review"


# ----------------------------------------------------------------------------- Darija model routing

WHISPER_ON_DARIJA = "السلام عليكم بغيت نصرح بواحد الحادثة نهار سبعطاش"  # Whisper's weak version


def _evidence(res, kind):
    return [e for e in res["evidence_store"]["evidences"] if e["attributes"].get("kind") == kind]


def test_darija_statement_uses_the_darija_model_transcript(monkeypatch):
    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=DARIJA)
    res = run()
    tr = _evidence(res, "audio_transcript")[0]
    assert tr["attributes"]["text"] == DARIJA and tr["attributes"]["language"] == "ary"
    assert tr["attributes"]["whisper_text"] == WHISPER_ON_DARIJA  # kept for comparison
    assert tr["confidence"] == audio_agent.DARIJA_CONFIDENCE
    assert tr["source_ref"].endswith("#t=0.0,3.0")  # Whisper's time span is kept
    # The Darija facts agree with the form (17 November, collision, left side): checked, and cited.
    assert not _unchecked(res)
    assert (res["decision"]["decision"], res["decision"]["route"]) == ("covered", "automatic")
    assert "ev-audio-aud-001-statement-incident-date" in res["decision"]["citations"]


def test_darija_misdetected_as_english_is_caught_by_the_darija_model_script(monkeypatch):
    """Whisper labelled 43 of 523 real Darija clips as French or English, always with low confidence."""
    fake_transcript(monkeypatch, "Salam alikoum, I want to declare an accident.", language="en", darija=DARIJA,
                    logprob=-0.9)
    res = run()
    assert _evidence(res, "audio_transcript")[0]["attributes"]["language"] == "ary"
    assert _evidence(res, "audio_incident_date")[0]["attributes"]["language"] == "ary"


def test_confident_french_statement_never_asks_the_darija_model(monkeypatch):
    """The Darija model can write French in Arabic letters (seen on AUD-003): it must not overrule
    a confident French transcript."""
    calls = fake_transcript(monkeypatch, *CONSISTENT, darija="لوڤير 17 novembre 2006 ام ياك رانسيو لوباركين")
    res = run()
    assert calls == []
    assert _evidence(res, "audio_transcript")[0]["attributes"]["language"] == "fr"
    assert (res["decision"]["decision"], res["decision"]["route"]) == ("covered", "automatic")


def test_unsure_french_statement_stays_with_whisper_when_the_darija_model_hears_french(monkeypatch):
    calls = fake_transcript(monkeypatch, *CONSISTENT, logprob=-0.3,
                            darija="Le 17 novembre 2006 j'ai eu un bateau à reculons ما فيها")
    res = run()
    assert calls
    tr = _evidence(res, "audio_transcript")[0]["attributes"]
    assert tr["language"] == "fr" and "whisper_text" not in tr
    assert (res["decision"]["decision"], res["decision"]["route"]) == ("covered", "automatic")


@pytest.mark.parametrize("darija,tokens,reason", [
    ("نورمالموند " * 60, 40, "repetitive"),
    (DARIJA, 200, "length cap"),
    ("", 0, "empty"),
])
def test_runaway_darija_output_is_rejected_and_whisper_kept(monkeypatch, darija, tokens, reason):
    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=darija, darija_tokens=tokens)
    res = run()
    tr = _evidence(res, "audio_transcript")[0]["attributes"]
    assert tr["text"] == WHISPER_ON_DARIJA and reason in tr["darija_model_rejected"]
    assert _unchecked(res) and res["decision"]["route"] == "human_review"


def test_a_looping_darija_output_does_not_turn_unsure_french_into_darija(monkeypatch):
    """Noisy French (AUD-008): Whisper unsure, MoulSot loops on the noise. The loop must not vote."""
    fake_transcript(monkeypatch, *CONSISTENT, logprob=-0.37, darija="نورمالموند " * 60)
    tr = _evidence(run(), "audio_transcript")[0]["attributes"]
    assert tr["language"] == "fr" and "repetitive" in tr["darija_model_rejected"]


def test_silence_never_reaches_the_darija_model(monkeypatch):
    """MoulSot invents text on silence: Whisper's speech gate runs first."""
    calls = fake_transcript(monkeypatch, "Sous-titres réalisés par la communauté d'Amara.org",
                            darija="الله تعالى خصو يعطيك العافية")
    res = run()
    assert calls == [] and _evidence(res, "audio_unreadable")


# ----------------------------------------------------------------------------- Darija facts, end to end

def run_claim(claim):
    res = process_claim(claim, DATA, use_llm=False)
    jsonschema.validate(res["evidence_store"], SCHEMA)
    return res


def moroccan_claim():
    """AUD-001 (17 November 2026, collision, lateral impact) with the amount also declared in dirhams,
    as in the written declaration behind the recording scripts."""
    return {**CLAIMS["AUD-001"], "estimated_amount_mad": 18500}


@pytest.mark.parametrize("sid,decision,route", [
    ("S1-A", "covered", "automatic"), ("S1-B", "covered", "automatic"), ("S1-C", "covered", "automatic"),
    ("S2-A", "undetermined", "fraud_review"), ("S2-C", "undetermined", "fraud_review"),
    ("S3-A", "undetermined", "human_review"),
    ("S4-A", "undetermined", "fraud_review"), ("S4-B", "undetermined", "fraud_review"),
    ("S5-A", "undetermined", "human_review"), ("S5-B", "undetermined", "human_review"),
    ("S6-A", "covered", "automatic"), ("S7-A", "covered", "automatic"),
])
def test_darija_scenarios_reach_the_route_the_recording_guide_expects(monkeypatch, sid, decision, route):
    """docs/audio/DARIJA_RECORDING_SCRIPTS.md §6: the target routes once Darija is supported."""
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS[sid][0])
    d = run_claim(moroccan_claim())["decision"]
    assert (d["decision"], d["route"]) == (decision, route)


def test_darija_amount_in_dirhams_is_compared_with_the_dirham_amount_on_the_form(monkeypatch):
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS["S5-A"][0])
    res = run_claim(moroccan_claim())
    issue = next(i for i in res["evidence_store_full"]["consistency"]["issues"] if i["code"] == "audio_amount_mismatch")
    assert "42000 MAD" in issue["description"] and "18500 MAD" in issue["description"]


def test_darija_amount_in_dirhams_is_not_compared_with_euros(monkeypatch):
    """No exchange rate is guessed: the claim in EUR only keeps the spoken dirhams as evidence."""
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=SCRIPTS["S5-A"][0])
    res = run()  # AUD-001: amount in EUR only
    assert _evidence(res, "audio_amount")[0]["attributes"]["amount_mad"] == 42000
    assert not any(i["code"] == "audio_amount_mismatch" for i in res["evidence_store_full"]["consistency"]["issues"])


def test_misheard_year_in_darija_goes_to_a_human_not_to_fraud_review(monkeypatch):
    """What MoulSot heard on AUD-011: "2006" instead of 2026, the rest right."""
    heard = ("السلام عليكم بغيت نصرح بواحد الحادثة نهار 17 نوفمبر 2006 تاني وعشرين وأنا كان ركنا الطوموبيل "
             "فالبريكينغ ضربت فواحد البوط بالجانب الليسر ديال الطوموبيل الباب القدام الليسر تفعس")
    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar", darija=heard)
    res = run()
    d = res["decision"]
    assert d["route"] == "human_review" and not d["fraud_signals"]
    issue = next(i for i in res["evidence_store_full"]["consistency"]["issues"] if i["code"] == "audio_date_mismatch")
    assert issue["severity"] == "minor"


def test_darija_statement_with_one_fact_is_not_checked_automatically(monkeypatch):
    fake_transcript(monkeypatch, WHISPER_ON_DARIJA, language="ar",
                    darija="السلام عليكم بغيت نصرح بواحد الحادثة ضربت الطوموبيل")
    res = run()
    assert _unchecked(res) and "only 1 checkable fact" in _unchecked(res)[0]["claim"]
    assert res["decision"]["route"] == "human_review"


def test_darija_without_the_darija_model_is_still_not_read(monkeypatch):
    """Whisper's Darija (59% character errors) is too poor to read facts from."""
    from tests.test_darija import SCRIPTS

    fake_transcript(monkeypatch, SCRIPTS["S1-A"][0], language="ar")  # no Darija model
    res = run()
    assert _unchecked(res) and not _evidence(res, "audio_incident_date")
    assert res["decision"]["route"] == "human_review"


def test_darija_model_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("VERICLAIM_DARIJA_MODEL", "none")
    assert audio_agent.darija_model() is None


def test_french_statement_without_any_checkable_fact_is_flagged(monkeypatch):
    fake_transcript(monkeypatch, "Bonjour, je vous appelle au sujet de mon dossier, merci de me rappeler.")
    res = run()
    assert _unchecked(res) and "no date" in _unchecked(res)[0]["claim"]
    assert res["decision"]["route"] == "human_review"


def test_without_backend_audio_is_marked_unanalysed_never_guessed(monkeypatch):
    monkeypatch.setenv("VERICLAIM_AUDIO_BACKEND", "none")
    res = run()
    kinds = [e["attributes"]["kind"] for e in res["evidence_store"]["evidences"] if e["source_type"] == "audio"]
    assert kinds == ["audio_unanalysed"]
    assert res["decision"]["decision"] == "covered"
    assert any(s["step"] == "audio_agent" and s["status"] == "extraction_failed" for s in res["trace"])


# ----------------------------------------------------------------------------- real model

def _model_cached() -> bool:
    engine = audio_agent.backend()
    try:
        if engine == "mlx":
            from huggingface_hub import snapshot_download

            snapshot_download(audio_agent.model_name(engine), local_files_only=True)
            return True
        if engine == "faster-whisper":
            from faster_whisper.utils import download_model

            download_model(audio_agent.model_name(engine), local_files_only=True)
            return True
    except Exception:
        return False
    return False


@pytest.mark.skipif(not _model_cached(), reason="no audio backend or Whisper weights not downloaded")
@pytest.mark.parametrize("claim_id", [c for c, e in EXPECTED.items() if not e["family"].startswith("noisy")])
def test_recorded_cases_end_to_end(claim_id):
    d = run(claim_id)["decision"]
    e = EXPECTED[claim_id]
    assert (d["decision"], d["route"]) == (e["coverage_decision"], e["route"])


@pytest.mark.skipif(not _model_cached(), reason="no audio backend or Whisper weights not downloaded")
def test_noisy_recording_is_never_sent_to_fraud_review():
    """At 10 dB SNR the transcript degrades; the claim may go to a human, never to fraud review."""
    assert run("AUD-008")["decision"]["route"] != "fraud_review"
