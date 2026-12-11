"""Audio lab: watch the audio agent work on one recording, step by step.

It runs the real agent (``audio_agent.analyse_audio``) once and records what each model did on the
way: how long it took on the GPU, what it heard, and why the recording was routed to Whisper or to
the Darija model. The evidence shown at the end is what the arbiter would read.
"""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st

from vericlaim.agents import audio_agent
from vericlaim.intake import Attachment
from vericlaim.schemas import EvidenceStore

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = [ROOT / "data/audio-claims/files", ROOT / "data/audio-real"]
AUDIO_EXT = (".m4a", ".wav", ".mp3", ".ogg", ".opus", ".flac", ".webm")
SR = 16_000


# ------------------------------------------------------------------------------ engine panel

def _engine_panel() -> None:
    engine = audio_agent.backend()
    cols = st.columns(4)
    if engine == "mlx":
        import mlx.core as mx

        info = mx.device_info()
        cols[0].metric("Inference engine", "MLX (Apple)", help="Apple's array framework; runs the models on the GPU through Metal.", border=True)
        cols[1].metric("Device", f"{info.get('device_name', '?')} · GPU", help=str(mx.default_device()), border=True)
        cols[2].metric("Unified memory", f"{info.get('memory_size', 0) / 2**30:.0f} GB", border=True)
        cols[3].metric("GPU memory held by models", f"{mx.get_active_memory() / 2**30:.2f} GB",
                       help="Grows when a model is loaded; stays while the app runs.", border=True)
    elif engine == "faster-whisper":
        cols[0].metric("Inference engine", "CTranslate2 (faster-whisper)", border=True)
        cols[1].metric("Device", "CPU or NVIDIA GPU", border=True)
    else:
        from app import audio_replay

        if audio_replay.active():
            st.info(audio_replay.NOTICE + " The microphone and uploads need the models: run the app locally "
                    "with `pip install -r requirements-audio.txt`.")
        else:
            st.warning("No speech-to-text engine installed: `pip install -r requirements-audio.txt`.")
    darija = audio_agent.darija_model()
    st.caption(
        f"Models: **Whisper** `{audio_agent.model_name()}` for French and English · **Darija model** "
        + (f"`{audio_agent.DARIJA_MODEL}` (MoulSot v0.3, Qwen3-ASR-1.7B), ready" if darija
           else "not available (not downloaded, turned off, or not on Apple Silicon)")
        + ". Everything runs on this computer: no audio leaves it. "
          "To watch the GPU work: Activity Monitor → Window → GPU History, then press Run.")


# ------------------------------------------------------------------------------ input

def _pick_recording() -> tuple[Path | None, str]:
    files = sorted(p for d in RECORDINGS if d.is_dir() for p in d.iterdir() if p.suffix.lower() in AUDIO_EXT)
    tab_file, tab_mic, tab_up = st.tabs(["Test recordings", "Record with the microphone", "Upload a file"])
    with tab_file:
        names = {f"{p.parent.name}/{p.name}": p for p in files}
        choice = st.selectbox("Recording", list(names), key="lab_file") if names else None
    with tab_mic:
        st.caption("Say a short claim statement in French, English or Darija, e.g. *« نهار سبعطاش نونبر ضربت "
                   "فواحد البوطو بالجنب الليسر »*. It stays on this computer and is deleted when the app stops.")
        mic = st.audio_input("Statement", key="lab_mic")
    with tab_up:
        up = st.file_uploader("Audio file", type=[e.strip(".") for e in AUDIO_EXT], key="lab_up")
    tmp = Path(tempfile.gettempdir()) / "vericlaim-lab"
    tmp.mkdir(exist_ok=True)
    if mic is not None:
        p = tmp / "microphone.wav"
        p.write_bytes(mic.getvalue())
        return p, "microphone"
    if up is not None:
        p = tmp / Path(up.name).name
        p.write_bytes(up.getvalue())
        return p, "upload"
    return (names[choice], "file") if choice else (None, "")


def _decode(path: Path) -> np.ndarray | None:
    try:
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                              "-ar", str(SR), "pipe:1"], capture_output=True, check=True).stdout
        return np.frombuffer(out, dtype=np.float32)
    except Exception:
        return None


def _waveform(audio: np.ndarray, spans: list[tuple[float, float, str]] | None = None) -> None:
    import matplotlib.pyplot as plt

    step = max(1, len(audio) // 4000)
    env = np.abs(audio[: len(audio) // step * step]).reshape(-1, step).max(axis=1)
    t = np.arange(len(env)) * step / SR
    fig, ax = plt.subplots(figsize=(10, 1.6))
    ax.fill_between(t, -env, env, color="#4a6fa5", linewidth=0)
    for i, (a, b, _) in enumerate(spans or []):
        ax.axvspan(a, b, color="#f2b134" if i % 2 else "#7cc49a", alpha=0.25)
        ax.text(a, 0.95 * (env.max() or 1), f"#{i}", fontsize=8, va="top")
    ax.set_xlim(0, max(t[-1] if len(t) else 1, 0.1))
    ax.set_yticks([])
    ax.set_xlabel("seconds")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


# ------------------------------------------------------------------------------ run with probes

def _run_agent(path: Path) -> dict:
    """Run the agent once; wrap its two model calls to record their output and timing."""
    probe: dict = {}
    real_transcribe, real_darija = audio_agent.transcribe, audio_agent.darija_transcribe

    def transcribe(p):
        t = time.perf_counter()
        out = real_transcribe(p)
        probe["whisper"] = {"seconds": time.perf_counter() - t, **out}
        return out

    def darija_transcribe(p, model):
        t = time.perf_counter()
        out = real_darija(p, model)
        probe["darija"] = {"seconds": time.perf_counter() - t, **out}
        return out

    store = EvidenceStore(claim_id="AUDIO-LAB")
    audio_agent.transcribe, audio_agent.darija_transcribe = transcribe, darija_transcribe
    t0 = time.perf_counter()
    try:
        status = audio_agent.analyse_audio(Attachment(path=path, kind="audio"), store)
    finally:
        audio_agent.transcribe, audio_agent.darija_transcribe = real_transcribe, real_darija
    probe["total"] = time.perf_counter() - t0
    probe["status"] = status.value if hasattr(status, "value") else str(status)
    probe["evidences"] = [e.model_dump() for e in store.evidences]
    return probe


# ------------------------------------------------------------------------------ display

def _step(title: str, ok: bool | None = None) -> None:
    icon = {True: "🟢", False: "🟠", None: "⚪"}[ok]
    st.markdown(f"#### {icon} {title}")


def _route_explanation(probe: dict) -> list[str]:
    w = probe.get("whisper") or {}
    kept, _ = audio_agent.usable_segments(w) if w else ([], [])
    text = " ".join(s["text"] for s in kept)
    conf = audio_agent.transcript_confidence(kept)
    lang = w.get("language")
    share = audio_agent.arabic_script_share(text)
    lines = [f"Whisper reports the language as **{lang}** with transcript confidence **{conf:.2f}**; "
             f"{share:.0%} of its letters are Arabic script."]
    says_darija = lang not in audio_agent.EXTRACTION_LANGUAGES or share > audio_agent.ARABIC_SCRIPT_MAX
    if not kept or sum(len(s["text"].split()) for s in kept) < audio_agent.MIN_SPEECH_WORDS:
        lines.append("Too little usable speech: the recording is marked unreadable and **no other model runs** "
                     "(the Darija model invents text on silence).")
    elif not says_darija and conf >= audio_agent.WHISPER_TRUSTED:
        lines.append(f"Clear French or English (confidence ≥ {audio_agent.WHISPER_TRUSTED}): **Whisper's transcript is "
                     "used** and the Darija model is not asked.")
    elif says_darija:
        lines.append("Whisper hears another language than French or English, or Arabic script: "
                     "**the Darija model is asked**.")
    else:
        lines.append(f"Whisper says French or English but is unsure (< {audio_agent.WHISPER_TRUSTED}): **the Darija model "
                     f"is asked**; if its output is mostly Arabic script (> {audio_agent.DARIJA_SCRIPT_MIN:.0%}), "
                     "the statement is Darija.")
    return lines


def _evidence_card(ev: dict, path: Path) -> None:
    a = ev["attributes"]
    color = {"audio_unparsed": "#fff3e0", "audio_unreadable": "#fdeceb", "audio_unanalysed": "#eeeeee"}.get(a.get("kind"), "#e7f6ee")
    st.markdown(f'<div style="background:{color};color:#222;border-radius:10px;padding:10px 14px;margin:6px 0">'
                f'🎙️ <b><code>{html.escape(ev["evidence_id"])}</code></b> · confidence {ev["confidence"]:.2f}<br>'
                f'{html.escape(ev["claim"])}<br><small>Source: <b>{html.escape(ev["source_ref"])}</b></small></div>',
                unsafe_allow_html=True)
    m = re.search(r"#t=([\d.]+),([\d.]+)$", ev["source_ref"])
    if m:
        st.audio(str(path), start_time=int(float(m.group(1))), end_time=int(float(m.group(2))) + 1)


def audio_lab_view() -> None:
    st.caption("Run the audio agent on one recording and see what happens inside: which model runs, on which "
               "chip, how long it takes, what it hears, and the evidence it hands to the arbiter.")
    _engine_panel()
    st.divider()

    path, origin = _pick_recording()
    if not path:
        st.info("No recording yet: pick one, record one or upload one.")
        return
    audio = _decode(path)
    st.audio(str(path))
    if audio is None or not len(audio):
        st.warning("ffmpeg cannot decode this file. The agent will mark it unreadable.")
    if not st.button("▶ Run the audio agent", type="primary"):
        if audio is not None and len(audio):
            _waveform(audio)
        return

    with st.spinner("Running on the GPU… (the first run also loads the models: a few seconds)"):
        probe = _run_agent(path)

    w, d = probe.get("whisper"), probe.get("darija")
    cols = st.columns(4)
    cols[0].metric("Audio length", f"{(w or {}).get('duration') or (len(audio) / SR if audio is not None else 0):.1f} s", border=True)
    cols[1].metric("Whisper", f"{w['seconds']:.2f} s" if w else "—", border=True)
    cols[2].metric("Darija model", f"{d['seconds']:.2f} s" if d else "not run", border=True)
    cols[3].metric("Agent total", f"{probe['total']:.2f} s", border=True)

    # 1. Whisper
    _step("1 · Whisper listens (speech detection + French/English transcription)", bool(w))
    if w:
        kept, dropped = audio_agent.usable_segments(w)
        if audio is not None and len(audio):
            _waveform(audio, [(s["start"], s["end"], s["text"]) for s in w["segments"]])
        rows = [{"#": i, "from (s)": round(s["start"], 1), "to (s)": round(s["end"], 1), "text": s["text"],
                 "log-prob": round(s["avg_logprob"], 2), "no-speech": round(s["no_speech_prob"], 2),
                 "repetition": round(s["compression_ratio"], 2),
                 "kept": "✅" if s in kept else f"❌ {next((x['dropped'] for x in dropped if x['text'] == s['text']), '')}"}
                for i, s in enumerate(w["segments"])]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(f"Engine `{w['backend']}` · model `{w['model']}` · greedy decoding, temperature 0 "
                   "(the same recording always gives the same text).")
    else:
        from app import audio_replay

        if audio_replay.active():
            st.info("Whisper is not installed on this host. If this is one of the 11 test recordings, its recorded "
                    "transcript is replayed in step 4; otherwise the recording is reported as not transcribed.")
        else:
            st.error("Whisper could not read the file (see the evidence below).")

    # 2. Routing
    _step("2 · Which model should read it?")
    if w:
        for line in _route_explanation(probe):
            st.markdown(f"- {line}")

    # 3. Darija model
    _step("3 · Darija model (MoulSot v0.3)", None if not d else not audio_agent.darija_rejection(d))
    if d:
        rate = d["tokens"] / max((w or {}).get("duration") or 1, 0.1)
        st.markdown(f'<div dir="auto" style="font-size:1.15rem;line-height:1.8;border:1px solid #ddd;border-radius:8px;'
                    f'padding:10px 14px">{html.escape(d["text"]) or "<i>(empty)</i>"}</div>', unsafe_allow_html=True)
        st.caption(f"{d['tokens']} tokens generated ({rate:.1f} per second of audio; cap {d['max_tokens']}) · "
                   f"repetition score {audio_agent.compression_ratio(d['text']):.2f} (limit {audio_agent.COMPRESSION_MAX}) · "
                   f"{audio_agent.arabic_script_share(d['text']):.0%} Arabic script")
        why = audio_agent.darija_rejection(d)
        if why:
            st.warning(f"Output rejected: {why}. Whisper's transcript is kept.")
    else:
        st.caption("Not run for this recording (see step 2).")

    # 4. Evidence
    _step("4 · Evidence handed to the arbiter", probe["status"] == "ok")
    st.caption(f"Agent status: `{probe['status']}`. Facts are read with rules: French and English from Whisper's "
               "transcript, Darija from the Darija model's (numbers, months, sides of the car, dirhams). A statement "
               "that cannot be read goes to a handler.")
    for ev in probe["evidences"]:
        _evidence_card(ev, path)
    with st.expander("Raw evidence records (JSON)"):
        st.json(probe["evidences"])
