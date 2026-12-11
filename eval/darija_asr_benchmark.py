"""Compare speech-to-text models on real Moroccan Darija speech.

Data: the Morocco test split of Casablanca (UBC-NLP, EMNLP 2024), real speakers
from Moroccan TV series with human transcriptions in Arabic script. Licence
CC BY-NC-ND 4.0: it is downloaded to the local Hugging Face cache and used for
evaluation only. No audio or transcript is copied into this repository, and the
per-clip hypotheses are written to data/audio-public/, which git ignores.

Models:
* whisper  - Whisper large-v3-turbo through mlx-whisper, with the audio agent's
             settings (language auto-detected, greedy decoding, temperature 0).
* moulsot  - atlasia/moulsot.v0.3 (Qwen3-ASR-1.7B fine-tuned on Darija) through
             mlx-audio, greedy, with the output capped at 25 tokens per second of
             audio so it cannot loop for minutes on a hard clip.

Metric: character error rate (CER) after a light Arabic normalisation.
Darija has no standard spelling, so the word error rate punishes harmless
spelling variants; it is reported too, but CER is the one to read. A clip whose
output is more than twice as long as its reference is counted as a runaway
(looping or invented text).

Run (Apple Silicon):
    pip install -r requirements-audio.txt -r requirements-darija.txt
    python -m eval.darija_asr_benchmark          # all 523 clips
Output: results/darija_asr_benchmark.{md,json} (aggregates only).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOCAL = ROOT / "data" / "audio-public"  # git-ignored

DATASET = "UBC-NLP/Casablanca"
SHARD = "Morocco/test-00000-of-00002.parquet"
WHISPER_MODEL = "mlx-community/whisper-large-v3-turbo"
MOULSOT_MODEL = "atlasia/moulsot.v0.3"
SR = 16_000
TOKENS_PER_SECOND = 25
RUNAWAY_RATIO = 2.0

# --------------------------------------------------------------------------- text

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # harakat + tatweel
_PUNCT = re.compile(r"[^\w\s]|_")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalise(text: str) -> str:
    """Remove what differs between transcribers without changing what was said."""
    t = unicodedata.normalize("NFKC", text or "").lower().translate(_ARABIC_DIGITS)
    t = _DIACRITICS.sub("", t)
    t = re.sub("[أإآٱ]", "ا", t)
    t = t.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    t = t.replace("گ", "ك").replace("ڭ", "ك").replace("ڤ", "ف")  # Moroccan letters written both ways
    t = _PUNCT.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def edits(ref, hyp) -> int:
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(ref, hyp)


def arabic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("؀" <= c <= "ۿ" for c in letters) / len(letters) if letters else 0.0


# --------------------------------------------------------------------------- data

def load_clips(n: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, SHARD, repo_type="dataset")
    table = pq.read_table(path)
    idx = sorted(random.Random(seed).sample(range(table.num_rows), min(n, table.num_rows)))
    rows = table.take(idx).to_pylist()
    return [{"seg_id": r["seg_id"], "reference": r["transcription"], "gender": r["gender"],
             "duration": r["duration"], "audio": decode(r["audio"]["bytes"])} for r in rows]


def decode(data: bytes) -> np.ndarray:
    """Any audio bytes -> 16 kHz mono float32, through ffmpeg."""
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le",
                          "-ac", "1", "-ar", str(SR), "pipe:1"],
                         input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


# --------------------------------------------------------------------------- models

def whisper_runner():
    import mlx_whisper
    from huggingface_hub import snapshot_download
    try:
        repo = snapshot_download(WHISPER_MODEL, local_files_only=True)
    except Exception:
        repo = snapshot_download(WHISPER_MODEL)

    def run(audio: np.ndarray) -> dict:
        r = mlx_whisper.transcribe(audio, path_or_hf_repo=repo, temperature=0.0,
                                   condition_on_previous_text=False, verbose=None)
        return {"text": r.get("text", ""), "language": r.get("language")}
    return run


def moulsot_runner():
    from huggingface_hub import snapshot_download
    from mlx_audio.stt.utils import load
    try:
        repo = snapshot_download(MOULSOT_MODEL, local_files_only=True,
                                 allow_patterns=["*.json", "*.txt", "*.safetensors"])
    except Exception:
        repo = snapshot_download(MOULSOT_MODEL, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    model = load(repo)

    def run(audio: np.ndarray) -> dict:
        cap = int(TOKENS_PER_SECOND * len(audio) / SR) + 20
        r = model.generate(audio, max_tokens=cap, temperature=0.0)
        lang = getattr(r, "language", None)
        if isinstance(lang, list):
            lang = ",".join(sorted({str(x) for x in lang})) or None
        return {"text": r.text, "language": lang}
    return run


RUNNERS = {"whisper": whisper_runner, "moulsot": moulsot_runner}


# --------------------------------------------------------------------------- scoring

def score(clips: list[dict], hyps: list[dict]) -> dict:
    ce = cn = we = wn = runaway = empty = 0
    per_clip_cer = []
    for c, h in zip(clips, hyps):
        ref, hyp = normalise(c["reference"]), normalise(h["text"])
        e = edits(ref, hyp)
        ce += e; cn += len(ref)
        we += edits(ref.split(), hyp.split()); wn += len(ref.split())
        per_clip_cer.append(e / max(len(ref), 1))
        runaway += len(hyp) > RUNAWAY_RATIO * max(len(ref), 1) + 10
        empty += not hyp
    secs = [h["seconds"] for h in hyps]
    audio = sum(c["duration"] for c in clips)
    langs: dict[str, int] = {}
    for h in hyps:
        langs[str(h.get("language"))] = langs.get(str(h.get("language")), 0) + 1
    return {
        "clips": len(clips),
        "cer": ce / cn, "wer": we / wn,
        "median_clip_cer": statistics.median(per_clip_cer),
        "runaway_outputs": runaway, "empty_outputs": empty,
        "mostly_arabic_script": sum(arabic_share(h["text"]) > 0.7 for h in hyps),
        "detected_language": dict(sorted(langs.items(), key=lambda kv: -kv[1])),
        "seconds_total": sum(secs), "real_time_factor": sum(secs) / audio,
        "seconds_max_clip": max(secs),
    }


def bootstrap_cer(clips, hyps, rounds=1000, seed=0) -> tuple[float, float]:
    pairs = [(len(normalise(c["reference"])), edits(normalise(c["reference"]), normalise(h["text"])))
             for c, h in zip(clips, hyps)]
    rng = random.Random(seed)
    vals = sorted(sum(e for _, e in s) / max(sum(n for n, _ in s), 1)
                  for s in ([rng.choice(pairs) for _ in pairs] for _ in range(rounds)))
    return vals[int(0.025 * rounds)], vals[int(0.975 * rounds)]


def paired_wins(clips, hyps_a, hyps_b) -> dict:
    a = b = tie = 0
    for c, ha, hb in zip(clips, hyps_a, hyps_b):
        ref = normalise(c["reference"])
        ea, eb = edits(ref, normalise(ha["text"])), edits(ref, normalise(hb["text"]))
        a += ea < eb; b += eb < ea; tie += ea == eb
    return {"a": a, "b": b, "tie": tie}


# --------------------------------------------------------------------------- report

def write_report(meta: dict, scores: dict, extra: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "darija_asr_benchmark.json").write_text(
        json.dumps({"meta": meta, "scores": scores, **extra}, indent=2, ensure_ascii=False) + "\n")
    names = list(scores)
    lines = [
        "# Darija speech-to-text benchmark",
        "",
        f"Data: {meta['clips']} clips ({meta['audio_minutes']:.1f} min) drawn at random (seed {meta['seed']}) "
        f"from the Morocco test split of Casablanca (UBC-NLP, EMNLP 2024): real speakers from Moroccan TV series, "
        f"human transcriptions in Arabic script ({meta['speakers']}). Generated by `eval/darija_asr_benchmark.py` "
        f"on {meta['machine']}.",
        "",
        "CER is the metric to read: Darija has no standard spelling, so the word error rate also counts "
        "harmless spelling variants. Lower is better.",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    rows = [
        ("Character error rate (CER)", lambda s: f"**{s['cer']:.1%}** (95% CI {s['cer_ci'][0]:.1%}–{s['cer_ci'][1]:.1%})"),
        ("Word error rate (WER)", lambda s: f"{s['wer']:.1%}"),
        ("Median CER per clip", lambda s: f"{s['median_clip_cer']:.1%}"),
        ("Runaway outputs (more than twice the reference)", lambda s: str(s["runaway_outputs"])),
        ("Empty outputs", lambda s: str(s["empty_outputs"])),
        ("Output mostly in Arabic script", lambda s: f"{s['mostly_arabic_script']}/{s['clips']}"),
        ("Language reported", lambda s: ", ".join(f"{k}: {v}" for k, v in s["detected_language"].items())),
        ("Real-time factor (processing time / audio time)", lambda s: f"{s['real_time_factor']:.2f}"),
        ("Slowest clip", lambda s: f"{s['seconds_max_clip']:.1f} s"),
    ]
    for label, fmt in rows:
        lines.append(f"| {label} | " + " | ".join(fmt(scores[n]) for n in names) + " |")
    if "paired" in extra:
        p = extra["paired"]
        lines += ["", f"Clip by clip: {names[0]} is closer to the reference on {p['a']} clips, "
                      f"{names[1]} on {p['b']}, tie on {p['tie']}."]
    lines += [
        "",
        "Caveats:",
        "* The clips are TV drama (scripted, clean studio sound, median about 3 s), not phone statements about a car accident. "
        "Results on real claim recordings can differ; the team's own recordings (`docs/audio/DARIJA_RECORDING_SCRIPTS.md`) are the final test.",
        "* MoulSot was trained on about 1,500 h of Moroccan YouTube audio. If some of those videos are the same series, "
        "its score is optimistic. The Casablanca test split is not documented as excluded from its training data.",
        "* Casablanca writes numbers in words; a model that writes digits (\"17\" for \"سبعطاش\") is counted as wrong on them.",
        "",
    ]
    (RESULTS / "darija_asr_benchmark.md").write_text("\n".join(lines))


def _machine() -> str:
    import platform
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        chip = platform.machine()
    return f"{chip}, {platform.system()}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=523, help="clips to draw (the shard has 523)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", default="whisper,moulsot")
    args = ap.parse_args()

    clips = load_clips(args.n, args.seed)
    print(f"{len(clips)} clips, {sum(c['duration'] for c in clips) / 60:.1f} min of audio", flush=True)
    LOCAL.mkdir(parents=True, exist_ok=True)

    hyps: dict[str, list[dict]] = {}
    scores: dict[str, dict] = {}
    for name in args.models.split(","):
        t0 = time.time()
        run = RUNNERS[name]()
        print(f"{name}: loaded in {time.time() - t0:.1f}s", flush=True)
        out = []
        for i, c in enumerate(clips, 1):
            t = time.time()
            try:
                r = run(c["audio"])
            except Exception as e:  # one broken clip must not stop the benchmark
                r = {"text": "", "language": None, "error": repr(e)[:200]}
            r["seconds"] = time.time() - t
            out.append(r)
            if i % 25 == 0:
                print(f"  {name} {i}/{len(clips)}", flush=True)
        hyps[name] = out
        scores[name] = score(clips, out)
        scores[name]["cer_ci"] = bootstrap_cer(clips, out)
        with open(LOCAL / f"casablanca_{name}.jsonl", "w") as f:
            for c, h in zip(clips, out):
                f.write(json.dumps({"seg_id": c["seg_id"], "reference": c["reference"], **h},
                                   ensure_ascii=False) + "\n")
        print(f"{name}: CER {scores[name]['cer']:.1%}  WER {scores[name]['wer']:.1%}", flush=True)
        del run

    meta = {
        "dataset": f"{DATASET} {SHARD}", "seed": args.seed, "clips": len(clips),
        "audio_minutes": sum(c["duration"] for c in clips) / 60,
        "speakers": f"{sum(c['gender'] == 'M' for c in clips)} male / {sum(c['gender'] == 'F' for c in clips)} female clips",
        "machine": _machine(),
        "models": {"whisper": WHISPER_MODEL, "moulsot": MOULSOT_MODEL},
    }
    extra = {}
    names = list(hyps)
    if len(names) == 2:
        extra["paired"] = paired_wins(clips, hyps[names[0]], hyps[names[1]])
    write_report(meta, scores, extra)
    print((RESULTS / "darija_asr_benchmark.md").read_text())


if __name__ == "__main__":
    sys.exit(main())
