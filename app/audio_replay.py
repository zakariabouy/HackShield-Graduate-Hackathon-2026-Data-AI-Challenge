"""Replay of recorded transcripts, for a host that has no speech-to-text model.

The speech models weigh 1.6 to 4 GB and the Darija one needs Apple Silicon, so a small hosted
demo cannot load them. On such a host the 11 test recordings of ``data/audio-claims`` are shown
with the transcripts the models produced on the team's machine, stored in
``results/audio_metrics.json`` by ``python -m eval.run_audio_eval``. Only the transcription is
replayed: fact extraction, comparison with the declaration, fraud scoring and the decision run
live. A recording that is not in that file is still reported as not transcribed.

This module is used by the demo app only. The pipeline and the evaluation never import it.
"""
from __future__ import annotations

import json
import math
import re
import struct
from functools import lru_cache
from pathlib import Path

from vericlaim.agents import audio_agent

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "audio_metrics.json"
RECORDINGS = ROOT / "data" / "audio-claims" / "files"
_real_analyse = audio_agent.analyse_audio
_real_backend = audio_agent.backend


@lru_cache(maxsize=1)
def _recorded() -> dict[str, dict]:
    if not METRICS.exists():
        return {}
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    return {c["claim_id"]: c for c in data.get("cases", [])}


def _case_for(path: Path) -> dict | None:
    """The recorded result for one of the committed test recordings, matched by name and size."""
    original = RECORDINGS / path.name
    try:
        same = original.exists() and original.stat().st_size == path.stat().st_size
    except OSError:
        same = False
    return _recorded().get(path.name.split("-statement")[0]) if same else None


def active() -> bool:
    """True when this host has no speech model and recorded transcripts are available."""
    return _real_backend() == "none" and bool(_recorded())


def source() -> str:
    s = json.loads(METRICS.read_text(encoding="utf-8")).get("summary", {}) if METRICS.exists() else {}
    return f"{s.get('model', 'Whisper')} and {s.get('darija_model', 'the Darija model')}"


def _duration(path: Path) -> float | None:
    """Length in seconds read from the MP4 header (no decoder needed)."""
    try:
        raw = path.read_bytes()
        i = raw.find(b"mvhd")
        if i < 0:
            return None
        if raw[i + 4] == 1:
            scale, length = struct.unpack(">IQ", raw[i + 24:i + 36])
        else:
            scale, length = struct.unpack(">II", raw[i + 16:i + 24])
        return round(length / scale, 2) if scale else None
    except Exception:
        return None


def _transcript(path: Path, case: dict) -> dict:
    text = case.get("transcript") or ""
    if not text:
        raise RuntimeError("no usable speech in the recorded run")
    if audio_agent.arabic_script_share(text) > 0.5:
        language = "ar"
    else:
        language = "en" if case.get("family", "").endswith("_en") else "fr"
    conf = case.get("transcript_confidence") or 0.0
    seconds = _duration(path) or round(len(text.split()) / 2.5, 1)
    # One segment per sentence, as the model produced; time is shared in proportion to length.
    parts = [x for x in re.split(r"(?<=[.!?\u061f])\s+", text) if x.strip()] or [text]
    total, t, segments = sum(len(x) for x in parts), 0.0, []
    for x in parts:
        end = t + seconds * len(x) / total
        segments.append({"start": round(t, 2), "end": round(end, 2), "text": x.strip(),
                         "avg_logprob": math.log(max(conf, 1e-6)), "no_speech_prob": 0.0, "compression_ratio": 1.0})
        t = end
    return {"backend": "replay", "model": f"recorded transcript ({source()})", "language": language,
            "duration": seconds, "segments": segments}


def _from_darija_model(case: dict) -> bool:
    """True when the recorded run read facts from an Arabic-script transcript, which only the Darija model allows."""
    text = case.get("transcript") or ""
    facts = [e for e in case.get("audio_evidence", []) if not e.endswith(("-transcript", "-not-checked"))]
    return bool(facts) and audio_agent.arabic_script_share(text) > 0.5


def analyse_audio(att, store):
    case = _case_for(Path(att.path)) if _real_backend() == "none" else None
    if case is None:
        return _real_analyse(att, store)
    saved = audio_agent.backend, audio_agent.transcribe, audio_agent.darija_model, audio_agent.darija_transcribe
    audio_agent.backend = lambda: "replay"
    audio_agent.transcribe = lambda p: _transcript(Path(p), case)
    audio_agent.darija_model = lambda: None
    if _from_darija_model(case):
        # The recorded transcript is the Darija model's: replay that model too, so that the facts
        # are read from it here exactly as they were on the team's machine.
        text = case["transcript"]
        audio_agent.darija_model = lambda: audio_agent.DARIJA_MODEL
        audio_agent.darija_transcribe = lambda p, model: {"text": text, "tokens": len(text.split()),
                                                          "max_tokens": 10 * len(text.split()) + 20}
    try:
        return _real_analyse(att, store)
    finally:
        audio_agent.backend, audio_agent.transcribe, audio_agent.darija_model, audio_agent.darija_transcribe = saved


def install() -> bool:
    """Make the audio agent replay recorded transcripts on this host. Returns whether it is active."""
    if active():
        audio_agent.analyse_audio = analyse_audio
    return active()


NOTICE = ("**Speech models are not installed on this host.** For the 11 test recordings, the transcript "
          "produced by the models on the team's machine is replayed from `results/audio_metrics.json`. "
          "Everything after transcription runs live here: fact extraction, comparison with the written "
          "declaration, fraud score and decision. Other recordings are reported as not transcribed.")
