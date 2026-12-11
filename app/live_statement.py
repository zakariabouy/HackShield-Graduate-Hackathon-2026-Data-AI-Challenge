"""Recorded statements in the demo: one recorded live on an open claim, and the team's real recordings.

* ``attach`` adds a recording (microphone or upload) to any claim. The whole pipeline then runs on it:
  transcript, facts, comparison with the written declaration, decision with citations.
* ``real_cases`` turns the recordings of ``data/audio-real/`` (git-ignored, made with
  docs/audio/DARIJA_RECORDING_SCRIPTS.md) into claims, each with the route its scenario expects.
* ``install_transcript_cache`` keeps each transcript for the life of the app, so clicking around a
  claim does not run the speech models again.

Live transcription needs the speech models on this machine; elsewhere the recording is attached and
reported as not transcribed. This module is used by the demo app only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from vericlaim.agents import audio_agent

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "audio-claims"
REAL = ROOT / "data" / "audio-real"
AUDIO_EXT = (".m4a", ".wav", ".mp3", ".ogg", ".opus", ".flac", ".webm", ".aac")
LIVE_NAME = "statement-live"

# docs/audio/DARIJA_RECORDING_SCRIPTS.md, sections 5 and 6
SCENARIOS = {
    "S1": ("consistent statement", "automatic"),
    "S2": ("different date", "fraud_review"),
    "S3": ("different damaged zone", "human_review"),
    "S4": ("different incident type", "fraud_review"),
    "S5": ("different amount", "human_review"),
    "S6": ("night, no witness", "automatic"),
    "S7": ("everyday ways of saying numbers", "automatic"),
}
VARIANTS = {"A": "Darija", "B": "Darija + French", "C": "Modern Standard Arabic"}
ROUTE_TEXT = {"automatic": "automatic decision (covered)", "fraud_review": "fraud review", "human_review": "human review"}
_NAME = re.compile(r"^DAR-(S\d)-([ABC])-([^-]+)-(.+)$", re.IGNORECASE)


def is_audio(name: str) -> bool:
    return Path(name).suffix.lower() in AUDIO_EXT


def declaration() -> dict:
    """The written declaration behind the recording scripts: 17 November 2026, collision while
    parking, left side, 1 850 EUR and 18 500 MAD. Same claim as AUD-001, without its recording."""
    claims = json.loads((AUDIO / "claims.json").read_text(encoding="utf-8"))
    c = copy.deepcopy(next(c for c in claims if c["claim_id"] == "AUD-001"))
    c["claim_id"] = "CLM-DAR-001"
    c["estimated_amount_mad"] = 18500
    c["attachments"] = [a for a in c["attachments"] if not is_audio(str(a))]
    return c


def attach(claim: dict, base: Path, data: bytes, ext: str) -> tuple[dict, Path]:
    """A copy of ``claim`` with the recording as its statement, in a folder of its own.

    The folder name comes from the recording's hash, so Streamlit reruns reuse the same files.
    Any recording already attached to the claim is replaced.
    """
    ext = ext if ext.startswith(".") else "." + ext
    digest = hashlib.sha1(data + json.dumps(claim, sort_keys=True, default=str).encode()).hexdigest()[:12]
    folder = Path(tempfile.gettempdir()) / "vericlaim-live" / digest
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for a in claim.get("attachments", []) if isinstance(claim.get("attachments"), list) else []:
        rel = str(a["path"] if isinstance(a, dict) else a)
        src = (Path(base) / rel).resolve()
        if is_audio(rel) or not src.is_file():
            continue
        dst = folder / src.name
        if not dst.exists():
            shutil.copy(src, dst)
        names.append(src.name)
    statement = folder / f"{LIVE_NAME}{ext.lower()}"
    if not statement.exists():
        statement.write_bytes(data)
    out = copy.deepcopy(claim)
    out["claim_id"] = f"{claim.get('claim_id', 'CLAIM')}-LIVE"
    out["attachments"] = names + [statement.name]
    return out, folder


def parse_name(stem: str) -> dict:
    m = _NAME.match(stem)
    if not m:
        return {}
    scenario, variant, speaker, place = m.group(1).upper(), m.group(2).upper(), m.group(3), m.group(4)
    what, route = SCENARIOS.get(scenario, ("scenario unknown", None))
    return {"scenario": scenario, "variant": VARIANTS[variant], "speaker": speaker, "place": place,
            "what": what, "expected_route": route}


def real_cases(policies: dict, folder: Path = REAL) -> dict[str, tuple[dict, Path, dict]]:
    """One claim per real recording: the written declaration plus that recording."""
    out = {}
    if not folder.is_dir():
        return out
    base = declaration()
    for p in sorted(folder.iterdir()):
        if not (p.is_file() and is_audio(p.name)):
            continue
        info = parse_name(p.stem)
        c = copy.deepcopy(base)
        c["claim_id"] = f"REAL-{p.stem}"
        c["attachments"] = base["attachments"] + [os.path.relpath(p, AUDIO)]
        if info:
            label = f"{p.stem} · {info['what']} · expected {ROUTE_TEXT.get(info['expected_route'], 'unknown')}"
        else:
            label = f"{p.stem} · scenario unknown (name it DAR-S<n>-<A|B|C>-<speaker>-<place>)"
        out[label] = (c, AUDIO, policies)
    return out


def expected_for(claim: dict) -> dict:
    """Scenario details of a real-recording claim, {} for any other claim."""
    cid = str(claim.get("claim_id", "")) if isinstance(claim, dict) else ""
    return parse_name(cid[len("REAL-"):]) if cid.startswith("REAL-") else {}


def can_transcribe() -> bool:
    return audio_agent.backend() != "none"


def engines() -> str:
    """Which speech models will run here, in words."""
    if not can_transcribe():
        return "no speech model on this machine"
    darija = audio_agent.darija_model()
    return audio_agent.model_name() + (" and MoulSot for Darija" if darija else " (no Darija model)")


# ------------------------------------------------------------------------------ transcript cache
def _key(path) -> tuple:
    st = os.stat(path)
    return str(Path(path).resolve()), st.st_size, st.st_mtime_ns


def cached(fn):
    """Remember ``fn(path, *rest)`` per file content (path, size, mtime) and arguments."""
    memo: dict = {}

    def wrapper(path, *rest):
        try:
            key = (_key(path), rest)
        except OSError:
            return fn(path, *rest)
        if key not in memo:
            memo[key] = fn(path, *rest)
        return copy.deepcopy(memo[key])

    wrapper.__wrapped__ = fn
    return wrapper


def install_transcript_cache() -> None:
    """Wrap the two speech-to-text calls of the audio agent once per process."""
    for name in ("transcribe", "darija_transcribe"):
        fn = getattr(audio_agent, name)
        if not hasattr(fn, "__wrapped__"):
            setattr(audio_agent, name, cached(fn))
