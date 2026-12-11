"""Audio agent: transcribes a spoken claim statement and extracts facts that can be checked.

Pipeline: Whisper large-v3-turbo (local) -> quality gate -> rule-based fact extraction
(incident date, incident type, damage zone, amount, unverifiable circumstances). Every fact
keeps the transcript segment it comes from and its time span in the recording, written as a
W3C media fragment (``statement.m4a#t=3.0,8.1``), so a handler can listen to the exact sentence.

Backends, chosen with ``VERICLAIM_AUDIO_BACKEND`` (auto | mlx | faster-whisper | none):

* ``mlx``            Apple Silicon GPU through mlx-whisper (about 1.4 s for a 17 s statement on an M4 Pro);
* ``faster-whisper`` CTranslate2 on CPU (int8) or an NVIDIA GPU (float16), for Windows and Linux.

Both run the same Whisper weights and give the same transcript on our test statements. With no
backend installed, the recording is marked ``audio_unanalysed`` and nothing is guessed, the same
way a photo is handled when no vision model is configured.

Languages: Whisper handles French and English. Moroccan Darija goes to a second model, MoulSot v0.3
(``atlasia/moulsot.v0.3``, Qwen3-ASR-1.7B fine-tuned on Darija, run through mlx-audio on Apple
Silicon or through qwen_asr on an NVIDIA GPU). On 523 real Moroccan clips it gets 19% of characters wrong against 59% for Whisper; see
results/darija_asr_benchmark.md. Whisper always runs first: its silence and noise gate decides
whether there is speech at all, because MoulSot invents text on silence. A recording is treated as
Darija when Whisper reports another language than French or English, or when either transcript is
mostly in Arabic script. MoulSot cannot be used to detect the language: it reports "Arabic" for
every recording, French and English included. Its output is rejected, and Whisper's transcript kept,
when it hits the length cap, repeats itself or is empty.

Facts are extracted from French and English by the rules below, and from a MoulSot Darija
transcript by ``darija.py`` (Darija numbers, months, sides of the car, dirhams, rials and
"مليون" centimes). A Darija statement needs at least two checkable facts (date, type, zone,
amount); with fewer, or without MoulSot (Whisper's Darija is too poor to read facts from), it gets an
``audio_unparsed`` evidence and sends the claim to a human: it is never ignored silently.

Two things this agent never does:
* judge sincerity from the voice. Voice-stress "lie detection" scored at chance level in field
  tests (NIJ, 2007). The recording is only used for *what* is said;
* make a decision. Its facts go to the consistency auditor, which can only add contradictions
  for a human or fraud review. Whisper invents text in about 1% of transcripts (Koenecke et al.,
  FAccT 2024), so a low-confidence transcript can never escalate a claim to fraud review on its own.
"""

from __future__ import annotations

import importlib.util
import math
import os
import platform
import re
import zlib
from datetime import date
from functools import lru_cache
from typing import Any

from ..intake import Attachment, ClaimFile
from ..schemas import Evidence, EvidenceStore, StepStatus
from ..zones import describe, strip_accents, zones_in
from . import darija as darija_facts
from .form_agent import _WEAK_CIRCUMSTANCE_WORDS

NAME = "audio_agent"

MLX_MODEL = "mlx-community/whisper-large-v3-turbo"
FW_MODEL = "large-v3-turbo"
DARIJA_MODEL = "atlasia/moulsot.v0.3"
DARIJA_TOKENS_PER_SECOND = 15  # output cap: the test statements need about 4 tokens per second
DARIJA_SCRIPT_MIN = 0.50       # MoulSot output mostly in Arabic script: the speaker used Darija or Arabic
# A French or English Whisper transcript at or above this confidence is trusted without asking the
# Darija model. On the 43 real Darija clips that Whisper labelled French or English its confidence was
# at most 0.65; on the French and English test statements it is 0.88-0.91 (0.69 for the noisy one).
# Below it, the Darija model's script decides: it can write French in Arabic letters, so it cannot
# overrule a confident French transcript.
WHISPER_TRUSTED = 0.80
# MoulSot gives no token probabilities. Its transcripts get the character accuracy it reached on
# real Moroccan speech (1 - 19.3% CER, results/darija_asr_benchmark.md) as their confidence.
DARIJA_CONFIDENCE = 0.80

# Whisper's own decoding thresholds, reused as a quality gate.
NO_SPEECH_MAX = 0.60        # a segment above this is probably silence or noise
LOGPROB_MIN = -1.0          # mean log-probability below this: the transcript is unreliable
COMPRESSION_MAX = 2.4       # above this, a segment is a repetition loop (a known hallucination)
MIN_SPEECH_WORDS = 3
# Languages the fact extractor understands. Any other statement (Moroccan Darija, Arabic, Darija
# mixed with French...) is transcribed and kept for the handler, but flagged as not checked, so it
# can never pass silently. Whisper reports Darija as "ar"; it has no separate code for it.
EXTRACTION_LANGUAGES = {"fr", "en"}
ARABIC_SCRIPT_MAX = 0.30  # above this share of Arabic letters, a "fr"/"en" transcript is code-switched
_LANGUAGE_NAMES = {"ary": "Moroccan Darija", "ar": "Arabic or Moroccan Darija", "fr": "French", "en": "English", "es": "Spanish",
                   "ber": "Amazigh", "zgh": "Amazigh"}
# Text that Whisper is known to produce on silence or music (training-data artefacts).
_HALLUCINATION_PHRASES = (
    "amara.org", "sous-titres realises", "sous-titrage", "merci d'avoir regarde", "abonnez-vous",
    "thanks for watching", "thank you for watching", "subtitles by", "please subscribe",
)

_MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
    "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_PATTERNS = (
    # "17 novembre 2026", "le 1er mars", "17 November 2026"
    re.compile(rf"(?<!\d)(?P<day>\d{{1,2}}|1er|premier)\s+(?P<month>{_MONTH_RE})(?:\s+(?P<year>\d{{4}}))?"),
    # "November 17, 2026", "November 17th"
    re.compile(rf"(?P<month>{_MONTH_RE})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<year>\d{{4}}))?"),
    # "17/11/2026"
    re.compile(r"(?<!\d)(?P<day>\d{1,2})[/.-](?P<month>\d{1,2})[/.-](?P<year>\d{4})"),
    # "2026-11-17"
    re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"),
)
# "1850 euros", "1 850 €", "1.850 euros", "1,850 euros", "1850,50 €". Thousands groups must have
# exactly 3 digits, so "…en 2026, 1850 euros" is not read as one number.
_NUM = r"\d{1,3}(?:[ .,  ]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_AMOUNT_RE = re.compile(
    rf"(?<![\d.,])(?P<num>{_NUM})\s*(?:€|euros?\b|eur\b)|€\s*(?P<num2>{_NUM})(?![\d])")
_GROUPED = re.compile(r"(\d{1,3}(?:[ .,  ]\d{3})+)(?:[.,](\d{1,2}))?")
# Words that make a date about the estimate or invoice rather than about the incident.
_DOCUMENT_WORDS = ("devis", "facture", "estimate", "quote", "invoice")

# Incident type keywords (accents stripped). A negated phrase is removed before matching.
_NEGATIONS = re.compile(
    r"(?:pas eu de|pas de|sans|aucun|aucune|no|without(?: a| any)?|did not|didn't|wasn't)\s+"
    r"(?:choc|collision|accident|impact|crash|accrochage)")
_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "collision": ("collision", "heurte", "percute", "accroche", "accrochage", "choc", "embouti", "carambolage",
                  "crash", "crashed", "hit", "bumped", "rear-ended", "impact"),
    "mechanical_failure": ("en panne", "panne", "moteur a lache", "casse moteur", "breakdown", "broke down",
                           "engine failure", "engine failed", "mechanical failure"),
    "theft": ("vol", "vole", "volee", "stolen", "theft"),
    "glass": ("pare-brise", "windshield", "windscreen"),
    "vandalism": ("vandalisme", "vandalise", "vandalism", "vandalised", "vandalized", "keyed"),
}


# --------------------------------------------------------------------------- transcription

def backend() -> str:
    """The transcription engine available on this machine."""
    want = os.environ.get("VERICLAIM_AUDIO_BACKEND", "auto").strip().lower()
    if want == "none":
        return "none"
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    if want in ("auto", "mlx") and apple_silicon and importlib.util.find_spec("mlx_whisper"):
        return "mlx"
    if want in ("auto", "faster-whisper") and importlib.util.find_spec("faster_whisper"):
        return "faster-whisper"
    return "none"


def model_name(engine: str | None = None) -> str:
    engine = engine or backend()
    return os.environ.get("VERICLAIM_AUDIO_MODEL") or (MLX_MODEL if engine == "mlx" else FW_MODEL)


@lru_cache(maxsize=2)
def _mlx_model_path(name: str) -> str:
    """Local folder of the MLX weights. Uses the cache without any network call once the model
    is downloaded, so the pipeline also runs offline (for example during a demo)."""
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(name, local_files_only=True)
    except Exception:  # not downloaded yet: fetch it once
        return snapshot_download(name)


def _use_torch_cuda_libraries() -> None:
    """On Windows, let CTranslate2 find the cuBLAS and cuDNN libraries that a CUDA build of PyTorch
    already ships, so that the separate nvidia-* packages are not needed. No effect elsewhere."""
    if platform.system() != "Windows" or not importlib.util.find_spec("torch"):
        return
    lib = os.path.join(os.path.dirname(importlib.util.find_spec("torch").origin), "lib")
    if os.path.isfile(os.path.join(lib, "cudnn64_9.dll")) and lib not in os.environ.get("PATH", ""):
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")


@lru_cache(maxsize=2)
def _faster_whisper_model(name: str):
    _use_torch_cuda_libraries()
    import ctranslate2
    from faster_whisper import WhisperModel

    cuda = ctranslate2.get_cuda_device_count() > 0
    return WhisperModel(name, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")


def transcribe(path: str) -> dict[str, Any]:
    """Transcribe one recording. Decoding is greedy at temperature 0 so that a rerun gives the
    same text (no random temperature fallback)."""
    engine = backend()
    name = model_name(engine)
    if engine == "mlx":
        import mlx_whisper
        from mlx_whisper.audio import SAMPLE_RATE, load_audio

        audio = load_audio(path)  # ffmpeg; raises on an undecodable file
        out = mlx_whisper.transcribe(audio, path_or_hf_repo=_mlx_model_path(name), temperature=0.0,
                                     condition_on_previous_text=False, verbose=None)
        segments = [{"start": s["start"], "end": s["end"], "text": s["text"].strip(),
                     "avg_logprob": s["avg_logprob"], "no_speech_prob": s["no_speech_prob"],
                     "compression_ratio": s["compression_ratio"]} for s in out["segments"]]
        return {"backend": engine, "model": name, "language": out.get("language"),
                "duration": round(len(audio) / SAMPLE_RATE, 2), "segments": segments}
    if engine == "faster-whisper":
        model = _faster_whisper_model(name)
        segs, info = model.transcribe(path, temperature=0.0, beam_size=5, vad_filter=True,
                                      condition_on_previous_text=False)
        segments = [{"start": s.start, "end": s.end, "text": s.text.strip(), "avg_logprob": s.avg_logprob,
                     "no_speech_prob": s.no_speech_prob, "compression_ratio": s.compression_ratio} for s in segs]
        return {"backend": engine, "model": name, "language": info.language,
                "duration": round(info.duration, 2), "segments": segments}
    raise RuntimeError("no audio backend installed (pip install -r requirements-audio.txt)")


# --------------------------------------------------------------------------- Darija model

def darija_model() -> str | None:
    """Local folder of the Darija model, or None when it cannot be used here.

    ``VERICLAIM_DARIJA_MODEL`` = ``none`` turns it off, or names another model or folder. The
    default model (4 GB) is only used once it is in the Hugging Face cache: the pipeline never
    starts a large download on its own. To fetch it once:
    ``huggingface-cli download atlasia/moulsot.v0.3 --exclude rng_state.pth``.
    """
    want = os.environ.get("VERICLAIM_DARIJA_MODEL", "").strip()
    if want.lower() == "none" or darija_engine() is None:
        return None
    return _darija_model_path(want or DARIJA_MODEL, explicit=bool(want))


def darija_engine() -> str | None:
    """How the Darija model runs here: ``mlx`` (Apple Silicon, mlx-audio), ``cuda`` (NVIDIA GPU,
    qwen_asr on PyTorch) or None. Without one of them a Darija statement goes to a person."""
    engine = backend()
    if engine == "mlx":
        return "mlx" if importlib.util.find_spec("mlx_audio") else None
    if engine == "faster-whisper" and importlib.util.find_spec("qwen_asr") and _torch_cuda():
        return "cuda"
    return None


@lru_cache(maxsize=1)
def _torch_cuda() -> bool:
    if not importlib.util.find_spec("torch"):
        return False
    import torch

    return bool(torch.cuda.is_available())


@lru_cache(maxsize=2)
def _darija_model_path(name: str, explicit: bool) -> str | None:
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.txt", "*.safetensors"]
    try:
        path = snapshot_download(name, local_files_only=True, allow_patterns=patterns)
    except Exception:
        path = snapshot_download(name, allow_patterns=patterns) if explicit else None
    # an interrupted download leaves the small files without the weights: that is not a usable model
    if path and not any(f.endswith(".safetensors") for f in os.listdir(path)):
        return None
    return path


@lru_cache(maxsize=1)
def _darija_loaded(path: str):
    if darija_engine() == "cuda":
        import torch
        from qwen_asr import Qwen3ASRModel

        model = Qwen3ASRModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
        model.model.generation_config.do_sample = False  # greedy, so that a rerun gives the same text
        return model
    from mlx_audio.stt.utils import load

    return load(path)


def darija_transcribe(path: str, model_path: str) -> dict[str, Any]:
    """Transcribe with the Darija model. Greedy, temperature 0, output capped by the audio length."""
    if darija_engine() == "cuda":
        from faster_whisper.audio import decode_audio

        rate = 16000
        audio = decode_audio(path, sampling_rate=rate)  # PyAV; raises on an undecodable file
        cap = int(DARIJA_TOKENS_PER_SECOND * len(audio) / rate) + 20
        model = _darija_loaded(model_path)
        model.max_new_tokens = cap
        text = (model.transcribe(audio=(audio, rate), language="Arabic")[0].text or "").strip()
        tokens = len(model.processor.tokenizer(text, add_special_tokens=False)["input_ids"])
        return {"text": text, "tokens": tokens, "max_tokens": cap}
    from mlx_whisper.audio import SAMPLE_RATE, load_audio

    audio = load_audio(path)
    cap = int(DARIJA_TOKENS_PER_SECOND * len(audio) / SAMPLE_RATE) + 20
    out = _darija_loaded(model_path).generate(audio, max_tokens=cap, temperature=0.0)
    return {"text": (out.text or "").strip(), "tokens": out.generation_tokens, "max_tokens": cap}


def compression_ratio(text: str) -> float:
    """Same measure as Whisper's: a looping transcript compresses very well."""
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def darija_rejection(out: dict[str, Any]) -> str | None:
    """Why a Darija-model transcript cannot be trusted, or None."""
    if not out["text"]:
        return "empty output"
    if out["tokens"] >= out["max_tokens"]:
        return "output hit the length cap (likely a repetition loop)"
    if compression_ratio(out["text"]) > COMPRESSION_MAX:
        return "repetitive output"
    return None


# --------------------------------------------------------------------------- quality gate

def usable_segments(transcript: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Split segments into (kept, dropped). Dropped: silence, repetition loops, known artefacts."""
    kept, dropped = [], []
    for s in transcript.get("segments", []):
        t = strip_accents(s.get("text", ""))
        why = None
        if not t.strip():
            why = "empty"
        elif s.get("no_speech_prob", 0.0) > NO_SPEECH_MAX and s.get("avg_logprob", 0.0) < LOGPROB_MIN:
            why = "no_speech"
        elif s.get("compression_ratio", 0.0) > COMPRESSION_MAX:
            why = "repetition"
        elif any(p in t for p in _HALLUCINATION_PHRASES):
            why = "known_hallucination"
        (dropped if why else kept).append({**s, **({"dropped": why} if why else {})})
    return kept, dropped


def transcript_confidence(segments: list[dict]) -> float:
    """exp(mean log-probability per token), weighted by segment length; 0 when nothing was kept."""
    if not segments:
        return 0.0
    weights = [max(1, len(s["text"].split())) for s in segments]
    mean = sum(w * s.get("avg_logprob", -5.0) for w, s in zip(weights, segments)) / sum(weights)
    return round(max(0.0, min(1.0, math.exp(mean))), 3)


# --------------------------------------------------------------------------- fact extraction

def _parse_date(m: re.Match) -> dict[str, Any] | None:
    raw_day, raw_month, raw_year = m.group("day"), m.group("month"), m.group("year")
    day = 1 if raw_day in ("1er", "premier") else int(raw_day)
    month = _MONTHS.get(raw_month) if not raw_month.isdigit() else int(raw_month)
    year = int(raw_year) if raw_year else None
    try:
        date(year or 2000, month, day)  # validates day/month (2000 is a leap year)
    except (TypeError, ValueError):
        return None
    return {"day": day, "month": month, "year": year,
            "date": date(year, month, day).isoformat() if year else None}


def _amount(raw: str) -> float | None:
    m = _GROUPED.fullmatch(raw)
    try:
        if m:
            return float(re.sub(r"\D", "", m.group(1)) + (f".{m.group(2)}" if m.group(2) else ""))
        return float(raw.replace(",", "."))
    except ValueError:
        return None


def _incident_type(text: str) -> tuple[str | None, list[str]]:
    t = _NEGATIONS.sub(" ", text)
    hits = {k: [w for w in words if re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t)]
            for k, words in _TYPE_KEYWORDS.items()}
    hits = {k: v for k, v in hits.items() if v}
    if not hits:
        return None, []
    ranked = sorted(hits.items(), key=lambda kv: len(kv[1]), reverse=True)
    if len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        return None, []  # as many words for two types: do not pick one
    return ranked[0][0], ranked[0][1]


def arabic_script_share(text: str) -> float:
    """Share of letters written in Arabic script (0 for an empty text)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ" or "ﭐ" <= c <= "ﻼ"
               for c in letters) / len(letters)


DARIJA_MIN_FACTS = 2  # a Darija statement is only checked when it gives at least two facts


def unsupported_reason(language: str | None, text: str, darija_model_text: bool = False) -> str | None:
    """Why the fact extractor cannot read this transcript, or None if it can."""
    share = arabic_script_share(text)
    if language == "ary" and darija_model_text:
        return None
    if language == "ary":
        return "the statement is in Moroccan Darija and no Darija speech model produced a usable transcript"
    if language not in EXTRACTION_LANGUAGES:
        name = _LANGUAGE_NAMES.get(language or "", language or "an unidentified language")
        return f"the statement is in {name}"
    if share > ARABIC_SCRIPT_MAX:
        return f"the statement mixes {_LANGUAGE_NAMES[language]} with Arabic or Darija ({share:.0%} Arabic script)"
    return None


def extract_facts(segments: list[dict]) -> dict[str, dict[str, Any]]:
    """Facts found in the kept transcript segments. Each fact keeps its source segment."""
    facts: dict[str, dict[str, Any]] = {}
    for i, s in enumerate(segments):
        text = s["text"]
        t = strip_accents(text)
        where = {"segment": i, "quote": text, "t_start": round(s["start"], 1), "t_end": round(s["end"], 1)}
        if "date" not in facts and not any(w in t for w in _DOCUMENT_WORDS):
            for pat in _DATE_PATTERNS:
                m = pat.search(t)
                parsed = _parse_date(m) if m else None
                if parsed:
                    facts["date"] = {**parsed, "span": m.group(0), **where}
                    break
        if "amount" not in facts:
            m = _AMOUNT_RE.search(t)
            value = _amount(m.group("num") or m.group("num2")) if m else None
            if value:
                facts["amount"] = {"amount_eur": value, "span": m.group(0).strip(), **where}
        zones = zones_in(text)
        if zones:
            z = facts.setdefault("zone", {"zones": set(), "quotes": [], "spans": []})
            z["zones"] |= zones
            z["quotes"].append(text)
            z["spans"].append((round(s["start"], 1), round(s["end"], 1)))
        weak = [w for w in _WEAK_CIRCUMSTANCE_WORDS if w in t]
        if weak:
            facts.setdefault("weak", {"words": [], "quotes": []})
            facts["weak"]["words"] += [w for w in weak if w not in facts["weak"]["words"]]
            facts["weak"]["quotes"].append(text)
    whole = strip_accents(" ".join(s["text"] for s in segments))
    itype, words = _incident_type(whole)
    if itype:
        facts["type"] = {"incident_type": itype, "keywords": words}
    if "zone" in facts:
        z = facts["zone"]
        facts["zone"] = {"zones": sorted(zones_in(" ".join(z["quotes"]))), "quotes": z["quotes"],
                         "t_start": z["spans"][0][0], "t_end": z["spans"][-1][1]}
    return facts


# --------------------------------------------------------------------------- agent

def _ref(name: str, start: float | None = None, end: float | None = None) -> str:
    return f"{name}#t={start:.1f},{end:.1f}" if start is not None and end is not None else name


def _route_darija(att: Attachment, whisper_text: str, language: str | None, whisper_conf: float,
                  meta: dict[str, Any]) -> tuple[bool, str | None]:
    """(is the statement in Darija?, the Darija model's transcript if it passes the checks).

    With no usable Darija transcript, Whisper's is kept. Notes what happened in ``meta``."""
    whisper_says_darija = (language not in EXTRACTION_LANGUAGES
                           or arabic_script_share(whisper_text) > ARABIC_SCRIPT_MAX)
    if not whisper_says_darija and whisper_conf >= WHISPER_TRUSTED:
        return False, None  # clear French or English: Whisper is the better model for it
    model = darija_model()
    if not model:
        if whisper_says_darija:
            meta["darija_model"] = "not available (Whisper transcript kept)"
        return whisper_says_darija, None
    try:
        out = darija_transcribe(str(att.path), model)
    except Exception as exc:
        meta["darija_model"] = f"failed: {type(exc).__name__}"
        return whisper_says_darija, None
    rejected = darija_rejection(out)
    if not whisper_says_darija and (rejected or arabic_script_share(out["text"]) <= DARIJA_SCRIPT_MIN):
        # The Darija model also hears French or English, or its output cannot be trusted to tell.
        if rejected:
            meta["darija_model_rejected"] = rejected
        return False, None
    meta["darija_model"] = DARIJA_MODEL if not os.path.isdir(model) else model
    meta["whisper_text"] = whisper_text
    if rejected:
        meta["darija_model_rejected"] = rejected
        return True, None
    meta["confidence_basis"] = "Darija model character accuracy on real Moroccan speech (benchmark)"
    return True, out["text"]


def analyse_audio(att: Attachment, store: EvidenceStore) -> StepStatus:
    base = f"ev-audio-{att.slug}"
    name = att.path.name
    engine = backend()
    if engine == "none":
        store.add(Evidence(
            evidence_id=f"{base}-unanalysed", source_type="audio", source_ref=name,
            claim=f"Recording {name} was not transcribed: no speech-to-text model is installed.",
            confidence=1.0, attributes={"kind": "audio_unanalysed", "file": name}, produced_by=NAME))
        return StepStatus.EXTRACTION_FAILED
    try:
        tr = transcribe(str(att.path))
    except Exception as exc:  # undecodable file, model failure...
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="audio", source_ref=name,
            claim=f"Recording {name} could not be decoded or transcribed ({type(exc).__name__}).", confidence=1.0,
            attributes={"kind": "audio_unreadable", "file": name, "error": str(exc)[:200]}, produced_by=NAME))
        return StepStatus.LOW_QUALITY

    kept, dropped = usable_segments(tr)
    conf = transcript_confidence(kept)
    meta = {"file": name, "backend": tr["backend"], "model": tr["model"], "language": tr.get("language"),
            "duration_s": tr.get("duration"), "segments_dropped": [d["dropped"] for d in dropped]}
    words = sum(len(s["text"].split()) for s in kept)
    if words < MIN_SPEECH_WORDS:
        store.add(Evidence(
            evidence_id=f"{base}-unreadable", source_type="audio", source_ref=name,
            claim=f"Recording {name} contains no usable speech; nothing can be taken from it.", confidence=0.95,
            attributes={"kind": "audio_unreadable", **meta}, produced_by=NAME))
        return StepStatus.LOW_QUALITY

    transcript = " ".join(s["text"] for s in kept)
    language = tr.get("language")
    is_darija, darija = _route_darija(att, transcript, language, conf, meta)
    if is_darija:
        language = meta["language"] = "ary"
    if darija:
        # Whisper's segments keep the time span; the text is the Darija model's, as one segment.
        kept = [{**kept[0], "end": kept[-1]["end"], "text": darija}]
        transcript, conf = darija, DARIJA_CONFIDENCE
    segs = [{"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"]} for s in kept]
    store.add(Evidence(
        evidence_id=f"{base}-transcript", source_type="audio", source_ref=_ref(name, kept[0]["start"], kept[-1]["end"]),
        claim=f"Transcript of recording {name} ({meta['language'] or 'unknown language'}): \"{transcript}\"",
        confidence=conf, attributes={"kind": "audio_transcript", "text": transcript, "segments": segs, **meta},
        produced_by=NAME))
    if not darija and conf < math.exp(LOGPROB_MIN):
        # Kept as a transcript for the handler, but no fact is extracted from unreliable text.
        return StepStatus.LOW_QUALITY

    # A transcript the extractor cannot read, or that yields nothing checkable, is flagged so that
    # a handler listens to it. Without this, a Darija statement contradicting the declaration
    # would leave no trace in the decision.
    why = unsupported_reason(language, transcript, darija_model_text=bool(darija))
    if why:
        facts = {}
    elif darija:
        facts = darija_facts.extract_facts(transcript, kept[0]["start"], kept[-1]["end"])
    else:
        facts = extract_facts(kept)
    checkable = [k for k in ("date", "type", "zone", "amount") if k in facts]
    if not why and not checkable:
        why = "no date, incident type, damage zone or amount was found in it"
    elif not why and darija and len(checkable) < DARIJA_MIN_FACTS:
        why = (f"the Darija statement gives only {len(checkable)} checkable fact ({', '.join(checkable)}); "
               f"at least {DARIJA_MIN_FACTS} are needed to check it automatically")
    if why:
        store.add(Evidence(
            evidence_id=f"{base}-not-checked", source_type="audio", source_ref=name,
            claim=f"Recording {name} was transcribed but could not be checked automatically: {why}. "
                  "A handler must listen to it.",
            confidence=1.0, attributes={"kind": "audio_unparsed", "reason": why, **meta}, produced_by=NAME))
        return StepStatus.EXTRACTION_FAILED

    if "date" in facts:
        d = facts["date"]
        said = d["date"] or f"{d['day']:02d}/{d['month']:02d} (no year said)"
        store.add(Evidence(
            evidence_id=f"{base}-incident-date", source_type="audio", source_ref=_ref(name, d["t_start"], d["t_end"]),
            claim=f"In the recorded statement the claimant gives the incident date as {said}: \"{d['quote']}\"",
            confidence=conf, attributes={"kind": "audio_incident_date", "file": name, "date": d["date"],
                                         "day": d["day"], "month": d["month"], "year": d["year"],
                                         "span": d["span"], "quote": d["quote"], "language": language},
            produced_by=NAME))
    if "type" in facts:
        ty = facts["type"]
        store.add(Evidence(
            evidence_id=f"{base}-incident-type", source_type="audio", source_ref=name,
            claim=f"The recorded statement describes a {ty['incident_type'].replace('_', ' ')} "
                  f"(words: {', '.join(ty['keywords'])}).",
            # Darija types need a verb or noun of the event with no negation before it ("ما ضربت" is not
            # a collision), so they are not discounted further than the transcript itself.
            confidence=conf if darija else round(conf * 0.9, 3),
            attributes={"kind": "audio_incident_type", "file": name, "language": language, **ty},
            produced_by=NAME))
    if "zone" in facts:
        z = facts["zone"]
        store.add(Evidence(
            evidence_id=f"{base}-zone", source_type="audio", source_ref=_ref(name, z["t_start"], z["t_end"]),
            claim=f"The recorded statement places the damage on {describe(z['zones'])}: \"{' '.join(z['quotes'])}\"",
            confidence=round(conf * 0.9, 3), attributes={"kind": "audio_zone", "file": name, "zones": z["zones"],
                                                         "quotes": z["quotes"]}, produced_by=NAME))
    if "amount" in facts:
        a = facts["amount"]
        money = {k: a[k] for k in ("amount_eur", "amount_mad") if k in a}
        said = " / ".join(f"{v:.0f} {k[-3:].upper()}" for k, v in money.items())
        unit = f" (said in {a['unit'].lower()}s)" if a.get("unit") in ("RIAL", "CENTIME") else ""
        store.add(Evidence(
            evidence_id=f"{base}-amount", source_type="audio", source_ref=_ref(name, a["t_start"], a["t_end"]),
            claim=f"In the recorded statement the claimant mentions {said}{unit}: \"{a['quote']}\"",
            confidence=conf, attributes={"kind": "audio_amount", "file": name, **money, "unit": a.get("unit"),
                                         "span": a["span"], "quote": a["quote"], "language": language},
            produced_by=NAME))
    if "weak" in facts:
        w = facts["weak"]
        store.add(Evidence(
            evidence_id=f"{base}-circumstances", source_type="audio", source_ref=name,
            claim=f"The recorded statement mentions circumstances that cannot be verified ({', '.join(w['words'])}).",
            confidence=conf, attributes={"kind": "audio_circumstances", "file": name, "weak_circumstances": w["words"],
                                         "quotes": w["quotes"]}, produced_by=NAME))
    return StepStatus.OK


def run(claim: ClaimFile, store: EvidenceStore) -> StepStatus:
    recordings = [a for a in claim.attachments if a.kind == "audio" and a.exists]
    if not recordings:
        return StepStatus.SKIPPED
    statuses = [analyse_audio(a, store) for a in recordings]
    return next((s for s in statuses if s != StepStatus.OK), StepStatus.OK)
