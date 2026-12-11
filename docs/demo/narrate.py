"""Add your own narration to the captions video: one recorded clip per line of the narration
script (``narration.json``, next to this file). Each clip starts when its caption appears on
screen. The picture is copied as it is, and the narration is mixed with the video's own sound
(the claimant's voice message).

    python docs/demo/narrate.py VIDEO --script        # the lines to read: when, how long, what
    python docs/demo/narrate.py VIDEO --clips DIR     # writes VIDEO-narrated.mp4

VIDEO is a captions video made by record_demo.py. Its timeline, the JSON file with the same name
(written by record_demo.py, and published next to the video), says when each caption appears and
when the voice message plays. DIR holds n-01, n-02... in any audio format, one per line; a missing
clip leaves its line silent. --clips also takes a single file read in one take, with a pause of
2 s or more between lines (and none inside a line). Needs Python 3.9+ and ffmpeg, nothing else.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "narration.json"
LEAD, GAP, WPS = 0.3, 0.4, 2.4  # start after the caption appears, silence kept before the next line, words per second spoken calmly
AUDIO_EXT = {".m4a", ".wav", ".mp3", ".aac", ".caf", ".ogg", ".opus", ".flac", ".aif", ".aiff", ".webm", ".mp4"}


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, args)], check=True)


def seconds(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def plan(timeline: dict, script: list[dict]) -> list[dict]:
    """Each line of the script with when it starts in the video and how many seconds it has: until
    the next line's caption appears, or until the voice message starts."""
    cues, rows, i = timeline["cues"], [], 0
    for n, line in enumerate(script, 1):
        while i < len(cues) and not cues[i]["title"].startswith(line["at"]):
            i += 1
        if i == len(cues):
            raise SystemExit(f'line {n}: no caption "{line["at"]}" in the video after line {n - 1}')
        rows.append({"n": n, "cue": cues[i]["t"], "start": round(cues[i]["t"] + LEAD, 2), "step": cues[i]["step"],
                     "title": cues[i]["title"], "say": line["say"]})
        i += 1
    talk_start, talk_end = timeline["statement"]
    for k, row in enumerate(rows):
        end = rows[k + 1]["cue"] if k + 1 < len(rows) else timeline["duration"]
        if row["start"] < talk_start:
            end = min(end, talk_start)
        elif row["start"] < talk_end:
            raise SystemExit(f"line {row['n']} starts while the voice message plays: move it in {SCRIPT.name}")
        row["room"] = round(end - row["start"] - GAP, 1)
    return rows


def print_script(timeline: dict, rows: list[dict]) -> None:
    """The script as a Markdown table, with the voice message in its place."""
    talk_start, talk_end = timeline["statement"]
    print("| # | Starts | Seconds | On screen | Say |\n| --- | --- | --- | --- | --- |")
    played = False
    for row in rows:
        if not played and row["start"] > talk_start:
            print(f"| | {clock(talk_start)} | {talk_end - talk_start:.0f} | Listen: the claimant's voice message "
                  "| *(nothing: the voice message plays)* |")
            played = True
        print(f"| {row['n']} | {clock(row['start'])} | {row['room']} | {row['title']} | {row['say']} |")
    long = [r for r in rows if len(r["say"].split()) / WPS > r["room"]]
    for r in long:
        print(f"\nline {r['n']} is probably too long: {len(r['say'].split())} words for {r['room']} s "
              f"(about {int(r['room'] * WPS)} words fit)")


def split_take(take: Path, count: int, tmp: Path) -> dict[int, Path]:
    """Cut a narration read in one take at its pauses of 2 s or more."""
    log = subprocess.run(["ffmpeg", "-i", str(take), "-af", "silencedetect=noise=-40dB:d=1.8", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    total, pos, parts = seconds(take), 0.0, []
    for s, e in zip(starts, ends + [total]):
        if s - pos > 0.3:
            parts.append((pos, s))
        pos = e
    if total - pos > 0.3:
        parts.append((pos, total))
    if len(parts) != count:
        raise SystemExit(f"{take.name}: {len(parts)} spoken parts found, {count} expected. Leave a pause of 2 s or "
                         "more between lines (and none inside one), or record one file per line.")
    files = {}
    for n, (a, b) in enumerate(parts, 1):
        files[n] = tmp / f"take-{n:02d}.wav"
        ffmpeg("-i", take, "-ss", f"{a:.2f}", "-to", f"{b:.2f}", files[n])
    return files


def prepare(src: Path, count: int, tmp: Path) -> dict[int, Path]:
    """The clips as clean mono WAV files, with the silence before and after the voice cut."""
    if src.is_file():
        raw = split_take(src, count, tmp)
    else:
        raw = {}
        for n in range(1, count + 1):
            found = sorted(p for p in src.glob(f"n-{n:02d}.*") if p.suffix.lower() in AUDIO_EXT)
            if found:
                raw[n] = found[0]
            else:
                print(f"line {n}: no n-{n:02d} clip in {src}, left silent")
    trim = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
    clips = {}
    for n, f in raw.items():
        clips[n] = tmp / f"n-{n:02d}.wav"
        ffmpeg("-i", f, "-af", f"{trim},areverse,{trim},areverse,highpass=f=80,afftdn=nf=-25", "-ac", 1, "-ar", 48000,
               clips[n])
    return clips


def narrate(video: Path, timeline: dict, rows: list[dict], clips: dict[int, Path], out: Path) -> None:
    for row in rows:
        if row["n"] in clips:
            over = seconds(clips[row["n"]]) - row["room"] - GAP
            if over > 0:
                print(f"line {row['n']} runs {over:.1f} s past its time, into the next line or the voice message: "
                      "read it faster or shorten it")
    has_sound = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip()
    inputs = ["-i", video]
    chains = ["[0:a]aresample=48000,aformat=channel_layouts=stereo[a0]" if has_sound else
              f"anullsrc=r=48000:cl=stereo,atrim=0:{timeline['duration']}[a0]"]
    placed = [row for row in rows if row["n"] in clips]
    for k, row in enumerate(placed, 1):
        inputs += ["-i", clips[row["n"]]]
        chains.append(f"[{k}:a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000,aformat=channel_layouts=stereo,"
                      f"adelay=delays={int(row['start'] * 1000)}:all=1[a{k}]")
    mixed = "".join(f"[a{k}]" for k in range(len(placed) + 1))
    graph = ";".join(chains) + f";{mixed}amix=inputs={len(placed) + 1}:duration=first:normalize=0:dropout_transition=0,"
    graph += "alimiter=limit=0.95[aout]"
    ffmpeg(*inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("video", type=Path, help="the captions video (its timeline JSON must sit next to it)")
    ap.add_argument("--timeline", type=Path, help="the video's timeline, if it is not VIDEO with .json")
    ap.add_argument("--script", action="store_true", help="print the lines with their times, as a Markdown table")
    ap.add_argument("--clips", type=Path, help="folder with n-01, n-02... or one file read in one take")
    ap.add_argument("--out", type=Path, help="default: VIDEO-narrated.mp4")
    a = ap.parse_args()
    timeline = json.loads((a.timeline or a.video.with_suffix(".json")).read_text(encoding="utf-8"))
    rows = plan(timeline, json.loads(SCRIPT.read_text(encoding="utf-8")))
    if a.script or not a.clips:
        print_script(timeline, rows)
    else:
        out = a.out or a.video.with_name(f"{a.video.stem}-narrated.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            narrate(a.video, timeline, rows, prepare(a.clips, len(rows), Path(tmp)), out)
        print(out)
