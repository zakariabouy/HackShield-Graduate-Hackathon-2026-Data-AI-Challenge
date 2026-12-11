"""Generate the synthetic audio-claim cases: data/audio-claims/{claims.json, expected-results.json, files/}.

Each case is the official CLM-SYN-001 claim (a covered collision, left side, 1850 EUR) with a recorded
statement added. The statement either agrees with the written declaration or contradicts it in one
controlled way. Labels follow from that construction and the contract clauses; they are not produced
by the pipeline.

The voices are macOS text-to-speech (``say``), so the generator only runs on a Mac. The resulting
.m4a files are committed, so the tests and the evaluation also run on Windows and Linux.

    python -m eval.generate_audio_claims            # adds missing recordings, keeps existing ones
    python -m eval.generate_audio_claims --force    # regenerates every recording
"""

from __future__ import annotations

import json
import shutil
import sys
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "audio-claims"
FR, FR2, EN, AR = "Flo (French (France))", "Eddy (French (France))", "Samantha", "Majed"

BASE_CLAIM = {
    "policy_id": "POL-SYN-AUTO-001",
    "incident": {"date": "2026-11-17", "type": "collision", "description": "Lateral impact while parking."},
    "estimated_amount_eur": 1850,
    "reported_by": "policyholder",
}
PHOTO, ESTIMATE = "../sample-claim/damage-left-side.svg", "../sample-claim/repair-estimate.txt"

# (case id, family, voice, spoken text or None, reference transcript, expected decision, expected route, effect)
CASES = [
    ("AUD-001", "consistent_fr", FR,
     "Bonjour, je vous appelle pour déclarer un sinistre. Le dix-sept novembre deux mille vingt-six, pendant une "
     "manœuvre de stationnement sur le parking public, j'ai heurté un poteau avec le côté gauche de ma voiture. "
     "La portière avant gauche est enfoncée. Le garage m'a fait un devis de mille huit cent cinquante euros.",
     "Bonjour, je vous appelle pour déclarer un sinistre. Le 17 novembre 2026, pendant une manœuvre de "
     "stationnement sur le parking public, j'ai heurté un poteau avec le côté gauche de ma voiture. La portière "
     "avant gauche est enfoncée. Le garage m'a fait un devis de 1850 euros.",
     "covered", "automatic", "none"),
    ("AUD-002", "consistent_en", EN,
     "Hello, I am calling to report a claim. On November seventeenth, twenty twenty-six, while parking in a public "
     "car park, I hit a post with the left side of my car. The front left door is dented. The garage quoted one "
     "thousand eight hundred and fifty euros.",
     "Hello, I am calling to report a claim. On November 17th, 2026, while parking in a public car park, I hit a "
     "post with the left side of my car. The front left door is dented. The garage quoted 1,850 euros.",
     "covered", "automatic", "none"),
    ("AUD-003", "date_contradiction", FR,
     "Le vingt-quatre novembre deux mille vingt-six, en me garant sur le parking public, j'ai heurté un poteau avec "
     "le côté gauche de ma voiture. La portière avant gauche est enfoncée. Le devis du garage est de mille huit "
     "cent cinquante euros.",
     "Le 24 novembre 2026, en me garant sur le parking public, j'ai heurté un poteau avec le côté gauche de ma "
     "voiture. La portière avant gauche est enfoncée. Le devis du garage est de 1850 euros.",
     "undetermined", "fraud_review", "audio_date_mismatch (material, C-04)"),
    ("AUD-004", "zone_contradiction", FR2,
     "Le dix-sept novembre deux mille vingt-six, j'ai heurté un poteau en reculant sur le parking. C'est le "
     "pare-chocs arrière qui est abîmé. Le devis s'élève à mille huit cent cinquante euros.",
     "Le 17 novembre 2026, j'ai heurté un poteau en reculant sur le parking. C'est le pare-chocs arrière qui est "
     "abîmé. Le devis s'élève à 1850 euros.",
     "undetermined", "human_review", "zone_mismatch_form_audio (minor)"),
    ("AUD-005", "type_contradiction", FR2,
     "Le dix-sept novembre deux mille vingt-six, ma voiture est tombée en panne sur le parking. Le moteur a lâché "
     "d'un coup, il n'y a pas eu de choc. Le garage m'a fait un devis de mille huit cent cinquante euros.",
     "Le 17 novembre 2026, ma voiture est tombée en panne sur le parking. Le moteur a lâché d'un coup, il n'y a "
     "pas eu de choc. Le garage m'a fait un devis de 1850 euros.",
     "undetermined", "fraud_review", "audio_type_mismatch (material, C-04)"),
    ("AUD-006", "amount_contradiction", FR,
     "Le dix-sept novembre deux mille vingt-six, sur le parking, j'ai heurté un poteau avec le côté gauche de ma "
     "voiture. Le garage m'a fait un devis de quatre mille deux cents euros.",
     "Le 17 novembre 2026, sur le parking, j'ai heurté un poteau avec le côté gauche de ma voiture. Le garage m'a "
     "fait un devis de 4200 euros.",
     "undetermined", "human_review", "audio_amount_mismatch (minor)"),
    ("AUD-007", "weak_circumstances", FR2,
     "Je ne sais pas exactement comment c'est arrivé, sans doute pendant la nuit sur le parking. J'ai retrouvé la "
     "portière gauche enfoncée le dix-sept novembre deux mille vingt-six au matin. Le devis est de mille huit "
     "cent cinquante euros.",
     "Je ne sais pas exactement comment c'est arrivé, sans doute pendant la nuit sur le parking. J'ai retrouvé la "
     "portière gauche enfoncée le 17 novembre 2026 au matin. Le devis est de 1850 euros.",
     "covered", "automatic", "weak_circumstances signal only (score 0.10, low)"),
    ("AUD-008", "noisy_consistent", FR,
     "Bonjour, je vous appelle pour déclarer un sinistre. Le dix-sept novembre deux mille vingt-six, pendant une "
     "manœuvre de stationnement sur le parking public, j'ai heurté un poteau avec le côté gauche de ma voiture. "
     "La portière avant gauche est enfoncée. Le garage m'a fait un devis de mille huit cent cinquante euros.",
     "Bonjour, je vous appelle pour déclarer un sinistre. Le 17 novembre 2026, pendant une manœuvre de "
     "stationnement sur le parking public, j'ai heurté un poteau avec le côté gauche de ma voiture. La portière "
     "avant gauche est enfoncée. Le garage m'a fait un devis de 1850 euros.",
     "covered", "automatic", "none (white noise at 10 dB SNR)"),
    # macOS has no Darija voice: Majed (Modern Standard Arabic) reads a Darija text. Real Darija is
    # harder for speech recognition; see docs/audio/DARIJA_RECORDING_SCRIPTS.md for real recordings.
    ("AUD-011", "arabic_voice_darija_text", AR,
     "السلام عليكم، بغيت نصرح بواحد الحادثة. نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا كنركن الطوموبيل "
     "فالباركينغ، ضربت فواحد البوطو بالجنب الليسر ديال الطوموبيل. الباب القدامي الليسر تفعص. الگاراج عطاني "
     "دوفي ديال تمنطاش ألف وخمسمية درهم.",
     "السلام عليكم بغيت نصرح بواحد الحادثة نهار سبعطاش نونبر ألفين وستة وعشرين وأنا كنركن الطوموبيل "
     "فالباركينغ ضربت فواحد البوطو بالجنب الليسر ديال الطوموبيل الباب القدامي الليسر تفعص الگاراج عطاني "
     "دوفي ديال تمنطاش ألف وخمسمية درهم",
     "undetermined", "human_review", "audio_not_checked: Darija/Arabic is transcribed but not yet analysed"),
    ("AUD-009", "silent_recording", None, None, "",
     "covered", "automatic", "audio_unreadable: an unusable optional recording does not block the claim"),
    ("AUD-010", "corrupt_recording", None, None, "",
     "covered", "automatic", "audio_unreadable: an undecodable file does not block the claim"),
]
NOISE_SNR_DB = 10.0


def _run(*cmd: str) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def _speak(text: str, voice: str, wav: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "s.aiff"
        _run("say", "-v", voice, "-o", str(aiff), text)
        _run("ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav))


def _add_noise(wav: Path, snr_db: float, seed: int = 7) -> None:
    with wave.open(str(wav)) as w:
        params, pcm = w.getparams(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
    rms = np.sqrt(np.mean(pcm[np.abs(pcm) > 0] ** 2))
    noise = np.random.default_rng(seed).normal(0, rms / 10 ** (snr_db / 20), pcm.shape)
    out = np.clip(pcm + noise, -32768, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())


def _to_m4a(wav: Path, m4a: Path) -> None:
    _run("ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "48k", str(m4a))


def main(force: bool = "--force" in sys.argv) -> None:
    if not (shutil.which("say") and shutil.which("ffmpeg")):
        raise SystemExit("needs macOS `say` and ffmpeg; the generated files are committed in data/audio-claims/")
    files = OUT / "files"
    files.mkdir(parents=True, exist_ok=True)
    claims, expected = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for cid, family, voice, spoken, reference, decision, route, effect in CASES:
            name = f"{cid}-statement.m4a"
            if (files / name).exists() and not force:
                pass  # keep committed recordings byte-identical; --force regenerates them
            elif family == "silent_recording":
                _run("ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                     "-t", "6", "-c:a", "aac", "-b:a", "48k", str(files / name))
            elif family == "corrupt_recording":
                (files / name).write_bytes(b"\x00\x00\x00\x18ftypM4A " + bytes(range(256)) * 8)
            else:
                wav = Path(tmp) / f"{cid}.wav"
                _speak(spoken, voice, wav)
                if family.startswith("noisy"):
                    _add_noise(wav, NOISE_SNR_DB)
                _to_m4a(wav, files / name)
            claims.append({"claim_id": cid, **json.loads(json.dumps(BASE_CLAIM)),
                           "attachments": [PHOTO, ESTIMATE, f"files/{name}"]})
            expected.append({"claim_id": cid, "family": family, "coverage_decision": decision, "route": route,
                             "expected_effect": effect, "voice": voice, "reference_transcript": reference})
    (OUT / "claims.json").write_text(json.dumps(claims, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "expected-results.json").write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(f"{len(claims)} cases written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
