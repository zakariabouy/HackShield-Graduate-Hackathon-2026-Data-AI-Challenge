# How the demo videos are made

Nobody records the screen by hand, and there is no video editing software involved.
[`record_demo.py`](record_demo.py) opens the real app in a headless Chromium browser
(Playwright) and goes through it scene by scene, as a user would: it opens a claim, clicks a
citation, ticks a box, uploads a recording. Playwright records the browser at 1600×900. The
captions, the highlighted parts and the title cards are drawn into the page by the program. ffmpeg
then trims the recording, adds the sound and writes an MP4.

Because the whole video is code, a new cut takes one command, and the same command gives the same
video. Every result on screen is computed live by the app, with its local models: nothing is staged.

## What you need

- **The app with its models**, as described in the main [README](../../README.md). Use a Python 3.12
  virtual environment with `requirements.txt`, then add:
  - `requirements-audio.txt` and the MoulSot weights, for the Darija statement. MoulSot runs on
    Apple Silicon through mlx-audio; this video was made on a Mac. On an NVIDIA GPU it can run
    through qwen_asr (commit 4ee8e4d), but that path has not been tried with the real weights yet.
    Without MoulSot the statement is not read and step 6 shows a different result.
  - `requirements-vision.txt` and the YOLO weights (`gh release download vision-yolo11m-1024 -D runs/vehide/weights`),
    for the real photo in step 7.
- **Playwright**: `pip install playwright`, then `playwright install chromium-headless-shell`. Any
  Python 3.9 or later works, including the app's own environment.
- **ffmpeg** and **ffprobe**: `brew install ffmpeg` on a Mac, `apt install ffmpeg` on Ubuntu.
- **The claimant's statement**: a recording of the Darija text in [VOICEOVER.md](VOICEOVER.md), §1.
  For a test, any recording works. If it is a synthetic voice, pass `--synthetic`: the video then
  says so on screen.

## Make a video

```bash
streamlit run app/streamlit_app.py      # terminal 1: leave it running on http://localhost:8501
python docs/demo/record_demo.py --statement data/audio-real/demo/statement.m4a --style captions   # terminal 2
```

This takes about 5 minutes:

1. **Warm-up** (about 1 minute). The speech and vision models load and the app's caches fill.
2. **Recording**, in real time (about 3.5 minutes). It runs in the background; nothing shows on screen.
3. **Mixing** (about 20 s).

The output goes to `data/audio-real/demo/video/`, which is git-ignored because the video carries a voice:

| File | What it is |
| --- | --- |
| `vericlaim-demo-captions.mp4` | The video. |
| `vericlaim-demo-captions.json` | Its timeline: when each caption appears and when the voice message plays. [`narrate.py`](narrate.py) uses it. |
| `demo-captions.webm`, `scenes-captions.json` | The raw recording and its timings, used to redo the sound without recording again (`--mix-only`). |

For the voice-over version, add `--style voice --voiceover data/audio-real/demo`. Recording the
voice-over clips is explained in [VOICEOVER.md](VOICEOVER.md).

| Option | Meaning |
| --- | --- |
| `--statement FILE` | The claimant's recording. It is played in step 6, then uploaded live in the app. Required. |
| `--style captions` | Every step explained on screen, with the voice message as the only sound. The default style is `voice`. |
| `--voiceover DIR` | Voice style only: `vo-01` to `vo-10`, or one file read in one take with pauses of 2 s or more. |
| `--synthetic` | Says on screen that the statement is a synthetic voice. |
| `--out DIR` | Where to write. The default is `data/audio-real/demo/video`. |
| `--warm FILE` | Another recording, used to load the speech models before recording. The default is `AUD-001`. |
| `--mix-only` | Keeps the recording and redoes the sound only. |

## How it works

1. **Warm-up.** A first browser session, which is not recorded, uploads another recording and
   opens every page once. The recorded run then never waits for a model to load or for the
   330-claim queue to be computed.
2. **Recording.** A second session records video. Each scene opens the app with a deep link
   (`?case=`, `?set=`, `?view=`) and waits until Streamlit has finished running (`Demo.idle`
   watches the status widget, so there are no fixed delays). Then it acts: clicks, ticks a box, or
   uploads the statement with `set_input_files` on the sidebar uploader.
3. **On-screen layers.** They are injected with `page.evaluate`. They let clicks through and never
   change the app.
   - The caption bar (`EXPLAIN_JS`): step *n* of 9, a title, one line of explanation and a progress bar.
   - The highlights (`SPOT_JS`): the screen dims, and each part being explained gets an amber
     outline and a label. The boxes come from Playwright's `bounding_box`, which also works inside
     the evidence graph and damage map iframes. A single sentence is boxed with a DOM range.
   - The cards: title, "How VeriClaim works" and close (`CARD_JS`, `FLOW_JS`).
4. **Timeline.** Each scene, each caption and the moment the statement must start are logged with
   their time in `scenes-captions.json`.
5. **Sound.** ffmpeg cuts the recording at the title card and brings each audio track to the same
   loudness (−16 LUFS). It places the statement, and the voice-over clips in the voice style, at
   their logged times, then encodes H.264 video and AAC audio.

## Change the video

The captions version is the function `scenes_captions()` in `record_demo.py`. A step takes a few lines:

```python
d.scene("fraud")                                    # a scene, for the timeline
d.chapter(3, "A suspect file · official case 3")    # the label: STEP 3 OF 9 · A SUSPECT FILE ...
d.explain("A suspect file", "Official case 3.")     # a caption while the page loads
d.open("case=CLM-SYN-003")                          # deep link; waits until the app is idle
d.beat("A suspicion never refuses a claim",         # caption title
       "No automatic decision: the file goes to fraud review (clause C-04).",   # one line of explanation
       [page.locator(".vc-decision")], ["Decision"], align="top")             # parts to outline, and their labels
```

- **`beat()`** does five things. It scrolls the first part into the space between the app header
  and the caption bar. It dims the rest of the screen, then outlines and labels each part. It
  writes the caption. Finally it waits long enough to read it: 3.8 to 7 s, depending on the
  number of words. Use `hold=` to set the time yourself.
- **What a part can be:**
  - a Playwright locator;
  - `("union", locator)` for all its matches together;
  - `("card", locator)` for the bordered card around it;
  - `("text", locator, ["a sentence"])` for one sentence inside it.
- **Clicking.** Call `d.clear()` before a click, so the highlight does not hide what changes.
  Then `d.click(locator)` clicks and waits until the app is idle again.
- **Finding a part.** Several kinds of locator work:
  - the app's own classes: `.vc-decision`, `.vc-strip`, `.vc-src`, `.vc-c-head`, `.vc-bar`,
    `.vc-gauge`, `.vc-doc`;
  - Streamlit's test ids: `stMetric`, `stDataFrame`, `stImage`, `stExpander`, `stSidebar`;
  - roles, for example `get_by_role("tab", name="Fraud score")`. The citation pills are radio
    buttons.

  `playwright codegen localhost:8501` shows the locator of whatever you click.
- **Deep links:**
  - `?case=` takes part of a case name;
  - `?set=` takes part of a set name: `voices`, `real`, `perturbed` or `hold-out`;
  - `?view=` takes `queue` or `results`.
- **The number of steps** is the `STEPS` constant.
- **The narration script** ([`narration.json`](narration.json)) is tied to the caption titles. After
  you rename or add a caption, run `python docs/demo/narrate.py VIDEO --script`. It stops if a
  line no longer finds its caption.

## Check a cut before sharing it

Make a contact sheet, one frame every 4 seconds:

```bash
ffmpeg -i vericlaim-demo-captions.mp4 -vf "fps=1/4,scale=400:-1,tile=4x14" -frames:v 1 sheet.jpg
```

Check for these problems:

- an outline that misses its part;
- a spinner or an error;
- a caption that covers what it talks about;
- a number that differs from `results/metrics.md`.

Then play the video with sound. In step 6, the app must hear 17 November, the right side and
18,500 dirhams, so that only the side conflicts with the file. If it hears something else,
record the statement again.

## What we learned on the way

- **Use Playwright's `chromium-headless-shell`.** With Chrome's new headless mode, the recorded
  video lost its bottom 90 pixels.
- **Warm up before recording.** Otherwise the first upload shows a long wait while the models load.
- **Wait for the app, not for a set time.** Streamlit reruns the whole page after each click, and
  `Demo.idle` waits until it has finished.
- **The overlay must sit above Streamlit's sidebar** (z-index 999995) and must let clicks through
  (`pointer-events: none`).
- **Move the mouse away after a click**, or a tooltip stays in the video.
- **MoulSot reads "ألفين وستة وعشرين" (2026) as 2006** and mishears some amounts. So the statement
  gives no year (the app then compares the day and month only) and says the amount as
  "ثمنطاش ألف وخمسمائة".
- **Synthetic voices are for tests only.** The macOS `say` voices are licensed for personal,
  non-commercial use, so they never go in a published video.
- **Voices are personal data.** Recordings stay in `data/audio-real/`, which is git-ignored, and
  are published only with the speaker's written consent.

## How this video was made

1. **The scene list** follows the run-through and the video plan in [DEMO_SCRIPT.md](../DEMO_SCRIPT.md).
   Each point is shown on a real case.
2. **The recorder was built scene by scene.** After each run, a frame from every caption was
   checked: the right part outlined, the label readable, no spinner. Every missed box was fixed.
3. **A synthetic stand-in statement** was used to set the timing and to check what the app hears.
   The Darija text was changed until the transcription gave the right date, side and amount.
4. **The final cut** uses a team member's own recording of the statement. The preview uses the
   stand-in, and says so on screen.

## Publish

Releases go on GitHub, next to the code:

```bash
gh release create demo-video --title "Demo video" --notes "..." \
  data/audio-real/demo/video/vericlaim-demo-captions.mp4 data/audio-real/demo/video/vericlaim-demo-captions.json
gh release upload demo-video data/audio-real/demo/video/vericlaim-demo-captions.mp4 --clobber   # replace a file
```

Publish the timeline JSON with the video, so others can add a narration with `narrate.py`.
