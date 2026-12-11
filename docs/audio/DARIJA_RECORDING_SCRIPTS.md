# Darija recording scripts

Claim statements in Morocco are mostly spoken in **Darija**, often mixed with French, sometimes in
Modern Standard Arabic. The audio agent currently extracts facts from French and English only; a
Darija statement is transcribed, flagged as *not checked* and sent to a human. These recordings are
the real test set we need to:

1. compare speech-recognition models on Darija (Whisper large-v3-turbo vs MoulSot and other
   Darija models), measured by **character error rate (CER)**, because Darija has no standard
   spelling and word error rate overstates errors;
2. build and evaluate the Darija fact extraction (date, incident type, zone, amount and currency).

No text-to-speech voice speaks Darija, so these must be real voices.

---

## 1. Before recording: consent and privacy

- A voice is **personal data** (Moroccan law 09-08, GDPR). Each speaker agrees in writing (a
  message is enough) to be recorded for this project, and says whether the files may be shared with
  the organisers.
- Recordings go in `data/audio-real/`, which is **git-ignored**. They are not pushed unless every
  speaker agrees in writing. Transcripts, metrics and the manifest can be committed.
- The facts are fictional. **Never say** a real name, address, plate number, phone number or
  policy number. If you improvise, invent everything.
- Each speaker gets an anonymous id: `spk01`, `spk02`, ...

## 2. How to record

- **Device:** your phone. Voice Memos (iPhone) or a recorder app (Android) gives `.m4a`. Also
  send 2–3 recordings as **WhatsApp voice notes**, which is how claimants really send them.
- **Rooms:** most in a quiet room, but also the noisy versions listed in §5 (street, café, car
  with the engine running).
- **Way of speaking:** talk the way you would tell your insurer on the phone. Do not read like a
  news presenter. Small changes of wording are fine and even useful, **but keep the facts exact**:
  the date, what happened, the damaged part and the amount.
- If you say something different from the script, **write down what you actually said** in the
  manifest (`said_text`). It is the reference used to score transcription.
- One statement per file, 15–40 seconds. Wait one second before speaking and after finishing.

## 3. File names and manifest

```
DAR-<scenario>-<variant>-<speaker>-<place>.m4a
DAR-S1-A-spk01-quiet.m4a
DAR-S3-B-spk02-cafe.m4a
DAR-S1-A-spk03-whatsapp.ogg
```

Variants: **A** = Darija, **B** = Darija mixed with French, **C** = Modern Standard Arabic (فصحى).

For each file add one line to `data/audio-real/manifest.csv`:

```csv
file,scenario,variant,speaker,place,device,said_text,amount_said,amount_mad,notes
DAR-S1-A-spk01-quiet.m4a,S1,A,spk01,quiet,iPhone 13,,تمنطاش ألف وخمسمية درهم,18500,
```

Leave `said_text` empty if you read the script exactly. `amount_mad` is the amount in dirhams,
whatever unit you used when speaking (dirhams, rials, "مليون").

## 4. The claim behind the statements

Every recording goes with the same written declaration. The statement either agrees with it or
contradicts it on one point:

| Field | Written declaration |
| --- | --- |
| Incident date | 17 November 2026 |
| Incident type | collision |
| Description | Choc latéral gauche en manœuvre de stationnement (left side impact while parking) |
| Amount declared | 18 500 MAD |

---

## 5. Scenarios

What to record, by priority:

| Priority | What | Files per speaker |
| --- | --- | --- |
| **1** | Variant **A** (Darija) of S1 to S7 | 7 |
| **2** | Variant **B** (Darija + French) of S1 to S5 | 5 |
| **3** | Variant **C** (فصحى) of S1, S2, S4 | 3 |
| **4** | S1-A again: in a noisy place, and as a WhatsApp voice note | 2 |

With 3 speakers, priority 1 and 2 alone give 36 recordings, which is enough for a first comparison.

### S1: consistent statement (expected: covered once Darija is supported)

Facts: 17 November 2026, collision while parking, left side, front-left door dented, 18 500 MAD.

**A. Darija**

> السلام عليكم، بغيت نصرّح بواحد الحادثة. نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا كنركن الطوموبيل
> فالباركينغ، ضربت فواحد البوطو بالجنب الليسر. الباب القدّامي الليسر تفعّص. الگاراج عطاني دوفي ديال
> تمنطاش ألف وخمسمية درهم.

**B. Darija + French**

> السلام عليكم، بغيت نديكلاري un sinistre. نهار 17 novembre 2026، كنت كنمانوفري فالparking، وضربت
> un poteau بالcôté gauche ديال الطوموبيل. la portière avant gauche تفعّصات. الgarage عطاني un devis
> ديال 18 500 درهم.

**C. فصحى**

> السلام عليكم، أود التصريح بحادث. في السابع عشر من نوفمبر ألفين وستة وعشرين، وأثناء ركن السيارة في
> الموقف، اصطدمت بعمود بالجانب الأيسر من السيارة. الباب الأمامي الأيسر متضرر. وقدّم لي المرآب تقديرًا
> للإصلاح بقيمة ثمانية عشر ألفًا وخمسمائة درهم.

### S2: different date (expected: fraud review, clause C-04)

Facts: same as S1 but the speaker says **24 November**, while the form says 17 November.

**A.** نهار **ربعة وعشرين نونبر** ألفين وستة وعشرين، وأنا كنركن الطوموبيل فالباركينغ، ضربت فواحد البوطو
بالجنب الليسر. الباب القدّامي الليسر تفعّص. الدوفي ديال الگاراج فيه تمنطاش ألف وخمسمية درهم.

**B.** نهار **24 novembre** 2026، كنت كنپاركي فالparking وضربت un poteau بالcôté gauche. la portière
avant gauche تفعّصات. الdevis ديال الgarage فيه 18 500 درهم.

**C.** في **الرابع والعشرين من نوفمبر** ألفين وستة وعشرين، وأثناء ركن السيارة في الموقف، اصطدمت بعمود
بالجانب الأيسر. الباب الأمامي الأيسر متضرر، وتقدير الإصلاح ثمانية عشر ألفًا وخمسمائة درهم.

### S3: different damaged zone (expected: human review)

Facts: 17 November 2026, collision while reversing, **rear bumper**, while the form says left side.

**A.** نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا راجع **اللور** فالباركينغ، ضربت فواحد البوطو.
**البارشوك اللوراني** هو اللي تهرّس. الدوفي جا تمنطاش ألف وخمسمية درهم.

**B.** نهار 17 novembre 2026، كنت كنرجع **en marche arrière** فالparking وضربت un poteau.
**le pare-chocs arrière** هو اللي تهرّس. الdevis جا 18 500 درهم.

### S4: different incident type (expected: fraud review, clause C-04)

Facts: 17 November 2026, **engine failure, no impact**, while the form says collision.

**A.** نهار سبعطاش نونبر ألفين وستة وعشرين، الطوموبيل **حبسات عليا** فالباركينغ. **الموطور تخسر** فجأة،
**ما ضربت فحتى شي حاجة**، ما كان حتى شي تصادم. الگاراج عطاني دوفي ديال تمنطاش ألف وخمسمية درهم.

**B.** نهار 17 novembre 2026، الطوموبيل **tombat en panne** فالparking. **le moteur تخسر** d'un coup،
**ما كان حتى choc**. الgarage عطاني un devis ديال 18 500 درهم.

**C.** في السابع عشر من نوفمبر ألفين وستة وعشرين، **تعطلت السيارة** في الموقف. توقف المحرك فجأة، **ولم يقع
أي اصطدام**. قدّم لي المرآب تقديرًا بقيمة ثمانية عشر ألفًا وخمسمائة درهم.

### S5: different amount (expected: human review)

Facts: like S1 but the speaker says **42 000 MAD**, while the form says 18 500 MAD.

**A.** نهار سبعطاش نونبر ألفين وستة وعشرين، فالباركينغ، ضربت فواحد البوطو بالجنب الليسر ديال الطوموبيل.
الگاراج عطاني دوفي ديال **جوج وربعين ألف درهم**.

**B.** نهار 17 novembre 2026، فالparking، ضربت un poteau بالcôté gauche. الgarage عطاني un devis ديال
**42 000 درهم**.

### S6: unverifiable circumstances (expected: covered, with a weak signal only)

Facts: car parked overnight, nobody saw anything, left door found dented on the morning of 17
November 2026, 18 500 MAD.

**A.** ما عرفتش مزيان كيفاش وقعات. كانت الطوموبيل واقفة فالباركينغ **فالليل**، و**ما كان حتى شي واحد**.
فالصباح ديال سبعطاش نونبر ألفين وستة وعشرين لقيت الباب الليسر مفعوص. الدوفي فيه تمنطاش ألف وخمسمية
درهم.

**B.** ما عرفتش كيفاش وقعات، الطوموبيل كانت garée فالparking **pendant la nuit**، وما كان حتى
**témoin**. le matin ديال 17 novembre 2026 لقيت la portière gauche مفعوصة. الdevis فيه 18 500 درهم.

### S7: everyday ways of saying numbers (Darija only; expected: covered)

Same facts as S1, said the way many people actually speak. The month is given as a number, the year
is left out, "left" is said as **الشمال**, and the amount is in centimes ("مليون").

**A.** نهار **سبعطاش فالشهر حداش**، ضربت بالجنب **الشمال** ديال الطوموبيل فواحد البوطو فالباركينغ.
الباب تفعّص. الدوفي جا **مليون وتمنمية وخمسين ألف**.

> In everyday speech "مليون" usually means one million **centimes** = 10 000 MAD, so this amount is
> 18 500 MAD. If you would say it differently (in rials, for example: 1 MAD = 20 rials), say it
> your way and write the dirham value in `amount_mad`. Fact extraction has to handle these units.

---

## 6. What each scenario tests

| Scenario | Form vs statement | Expected route | Route on the written script today |
| --- | --- | --- | --- |
| S1 | agree | automatic (covered) | automatic (covered) |
| S2 | date differs | fraud review | fraud review |
| S3 | zone differs | human review | human review |
| S4 | type differs | fraud review | fraud review |
| S5 | amount differs | human review | human review |
| S6 | night, no witness | automatic (covered, weak signal) | automatic (covered, weak signal) |
| S7 | agree, everyday numbers | automatic (covered) | automatic (covered) |

The last column is measured on the written scripts, as if the Darija speech model had transcribed
them perfectly (tests/test_audio.py). On real recordings, transcription errors can change a fact.
The safeguards are:
- a fact that cannot be read leaves the statement with fewer than two facts, so it goes to a human;
- a year heard differently only sends the claim to a human.

These recordings measure how often that happens.
