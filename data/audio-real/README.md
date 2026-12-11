# Real voice recordings (local only)

Put the recordings made with [docs/audio/DARIJA_RECORDING_SCRIPTS.md](../../docs/audio/DARIJA_RECORDING_SCRIPTS.md)
in this folder, together with `manifest.csv`.

Everything here except this README is **git-ignored**: a voice is personal data. Do not force-add
the audio files unless every speaker has agreed in writing to share them.

```csv
file,scenario,variant,speaker,place,device,said_text,amount_said,amount_mad,notes
```

In the demo app (`streamlit run app/streamlit_app.py`), each recording named as in the scripts
(`DAR-S2-A-spk01-quiet.m4a`) appears in the claims list **Darija statements (real voices)**, attached
to the written declaration, with the route its scenario expects. Transcription runs on the machine,
with the speech models of `requirements-audio.txt`.
