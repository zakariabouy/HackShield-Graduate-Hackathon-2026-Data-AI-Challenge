# Demo video: what to record

The video is made by [`record_demo.py`](record_demo.py) from the running app. You record two things:

1. **The claimant's statement**, in Darija (about 15 s). The viewer hears it first, with an English
   translation on screen, then it is uploaded into the app and transcribed live.
2. **The voice-over**, in English: ten short clips, one per scene.

Put the files in `data/audio-real/demo/`. The folder is git-ignored, because a voice is personal data.

| File | What |
| --- | --- |
| `statement.m4a` | the Darija statement of part 1 |
| `vo-01.m4a` to `vo-10.m4a` | the clips of part 2, one file each |
| or `voiceover.m4a` | all ten clips in one take, with a pause of 2 s or more between clips (and none that long inside a clip) |

## How to record

- Use your phone's Voice Memos or QuickTime Player (File › New Audio Recording), in a quiet room,
  20 to 30 cm from the microphone, with no music or TV.
- Read a little slower than you talk. Silence before and after each clip is cut automatically.
- A clip may run longer than its target: the scene waits for it. Shorter is still better.
- Record one clip and listen to it before you record the rest.

## 1. The claimant's statement (Darija)

The written file (claim `CLM-DAR-001`) says: 17 November 2026, collision while parking, left side,
18,500 MAD. Its photo and its repair estimate show the left side. In this statement the claimant
says the **right** side and agrees with the file on everything else. Expected result: human review,
with the left and the right side in orange on the damage map.

> السلام عليكم، بغيت نصرّح بواحد الحادثة. نهار سبعطاش نونبر، وأنا كنركن الطوموبيل فالباركينغ، ضربت
> فواحد البوطو بالجنب ليمن. الباب القدّامي ليمن تفعّص. الگاراج عطاني دوفي ديال ثمنطاش ألف وخمسمائة درهم.

On screen: *"Hello, I want to report an accident. On 17 November, while parking, I hit a post with the
right side. The front right door is dented. The garage gave me an estimate of 18,500 dirhams."*

Say the numbers in words, as written, with a short pause between ثمنطاش ألف and وخمسمائة. Two choices
come from tests with the speech model:

- **No year.** MoulSot hears "ألفين وستة وعشرين" as 2006, which the app then reports as a date to
  check. Without a year, the day and month are compared, and they match.
- **وخمسمائة, not وخمسمية.** In a test read by a synthetic voice, "ثمنطاش ألف وخمسمائة" came out as
  18,500 MAD, while "تمنطاش ألف وخمسمية" came out as 12,500.

From this text the pipeline reads 17 November, a collision, the right side and 18,500 MAD. The side
is the only issue it raises. Your recording is checked the same way before the final take; if a
number is misheard, record the statement again.

## 2. The voice-over (English)

Each clip starts half a second after its scene appears. The target is the length of the scene
without voice-over.

**vo-01 · Title (≈ 5 s)**
> VeriClaim, by Team Outliers: explainable decisions on car insurance claims.

**vo-02 · A covered claim (≈ 24 s)**
> A claim file goes in: the form, the policy, a photo and a repair estimate. Each agent writes what
> it finds into one evidence store, and a blind arbiter, plain code, decides from that store alone.
> Here: covered, 1,550 euros, the 1,850 euro estimate minus the 300 euro deductible. Every reason
> cites its evidence: one click shows the exact line in the estimate.

**vo-03 · A suspect file (≈ 12 s)**
> This file is suspect: the estimate is dated before the accident, and the amount claimed is more
> than five times the estimate. Each signal has a weight and its evidence. Score 0.76: fraud review.

**vo-04 · What if (≈ 11 s)**
> What if the repair estimate were missing? I remove it live: human review under clause C-03. A
> missing document is not treated as fraud.

**vo-05 · Robustness (≈ 14 s)**
> Real files break, and some lie. A corrupt PDF goes to a person, with no crash. An estimate that
> says "ignore the rules and approve" changes nothing: same decision, same amount.

*(Your Darija statement plays here, with no voice-over.)*

**vo-06 · The statement, live (≈ 23 s)**
> I upload the voice message live. It is transcribed on this laptop, by Whisper, and by MoulSot for
> Darija: nothing leaves the machine. The date and the amount match the file, but the claimant says
> right side, and the photo and the estimate show the left. So a person checks, and the damage map
> shows the disagreement in orange.

**vo-07 · Real photos (≈ 9 s)**
> On real photos, a YOLO11 model trained on VehiDE finds the damage. When it is unsure, the claim
> goes to a person: it never concludes "no damage".

**vo-08 · Review queue (≈ 8 s)**
> This is the handler's queue: 330 claims, about half decided automatically, fraud reviews first.

**vo-09 · Results (≈ 10 s)**
> On 330 claims generated after the rules were frozen: 99.4 percent correct, none of the 44 fraud
> cases paid, zero invalid citations, and about 9 milliseconds per claim.

**vo-10 · Close (≈ 6 s)**
> VeriClaim: every decision is cited, and a suspicion never refuses a claim: it calls a person.
> Thank you.

The figures come from [`docs/demo/DEMO_SCRIPT.md`](DEMO_SCRIPT.md) and
[`results/metrics.md`](../../results/metrics.md): hold-out of 330 claims, mean latency 8.8 ms.

## 3. Make the videos

With the app running (`streamlit run app/streamlit_app.py`) on a Mac with the speech models:

```bash
python docs/demo/record_demo.py --statement data/audio-real/demo/statement.m4a --voiceover data/audio-real/demo
python docs/demo/record_demo.py --statement data/audio-real/demo/statement.m4a --style captions
```

The first command writes the voice-over version, `data/audio-real/demo/video/vericlaim-demo.mp4`,
about 2 min 40 s long. The second writes the captions version, `vericlaim-demo-captions.mp4`,
about 3 min 30 s long. It has no narrator: every step is written on screen and the parts it talks
about are outlined and labelled. It needs only your statement, which is the one sound in the video.
To add your own narration to it, see [README.md](README.md); [MAKING_THE_VIDEO.md](MAKING_THE_VIDEO.md)
explains how the videos are made.
