# The intake detector's occlusion rules, and the accuracy before and after each change

Date: 4 November 2026. System: `C:\medcareai\MedAiCarePlus`, branches `intake-ownership-grace`, `intake-depth`,
`intake-objects`, `intake-ownership-memory` (stacked, none merged or deployed). Measured with the harness in
`C:\pilldetector` on the 33 clips in `C:\Users\Pearl\Downloads\pillintakeai` (20 "took", 13 "did not take").
Full detail, per-clip tables and the commands are in `C:\pilldetector\REPORT.md`.

## 1. Is it right to penalise occlusion?

Occlusion is normal when taking a pill: the fingers must reach the lips, so from a front camera the mouth is
covered at the exact moment that matters. The detector does **not** penalise the mouth being covered as such,
and its timing logic tolerates the hand disappearing for up to 0.85 s. What it penalises is the **shape** of the
hand that covers the mouth. Three rules do that. Of the 33 clips, 13 real intakes and 9 non-intakes produced an
event; this is what each rule is worth on them:

| Rule (`app/services/intake_temporal.py`, `intake_detection.py`) | Effect | Real intakes it hits | Non-intakes it hits | Verdict |
|---|---|---|---|---|
| **Contradiction**: a flat palm over the mouth (mouth-cover score ≥ 0.45), or the knuckles inside the mouth box with no grip recognised | the event is capped at 0.48, and the policy never auto-logs it | 9 of 13 | 6 of 9 | Fires on almost everything, so it separates nothing |
| **Grip required for 0.82**: a pinch (thumb to index < 0.38 of the palm, index straight, at least two fingers out) or a loose grip (< 0.75 of the palm, 1 to 3 fingers out) | no grip seen means 0.48 | misses 5 of 13 | correctly absent in 8 of 9 | The one informative hand-shape rule, but it reads a natural bent-index pinch as a fist |
| **Hand lost at the mouth**: the hand model loses the hand over the mouth and it is not found again within 0.85 s | forced 0.48 (no withdrawal was seen) | none on the clips; both webcam gestures of 4 Nov | none | Defensible, but the window is short for a close camera |

Only two bands exist: 0.82 ("coherent delivery": a grip seen, a visible withdrawal, no contradiction, not a
flat palm most of the time) and 0.48 (everything else). On the clips the 0.82 band was reached by 4 of 13 real
intakes and by 1 non-intake (the phone call, which the object veto handles).

**Opinion.** The rule that is actually wrong is not "occlusion is bad". It is that *a hand at the mouth with no
recognised grip counts as a palm touch*, combined with a grip recogniser that reads a bent-index pinch as a
fist. Together they turn a normal intake into a contradiction and cap it at 0.48; on the clips that happened
to 9 of the 13 real intakes. The flat-palm-over-mouth part (a cough, a yawn, a wipe) is sound and should stay.

What to change, each measured on the clips before keeping it:

1. **Widen the grip.** Thumb-to-index contact with a half-bent index (tip at least 0.85 of the knuckle's
   distance from the palm centre) is a pinch whatever the other fingers do. Today the index must be straight
   (ratio > 1.12) and at least two fingers out, or the hand is a fist and a fist is never a grip.
2. **Make "palm touch" require an open or flat hand**, not merely "no grip".
3. **Use the mouth timing.** In the real intakes the mouth was closed until the hand arrived (open 0 to 29 % of
   the 1.5 s before the approach); in the false prompts it was already open (23 to 82 %, seven of eight at 35 %
   or more). "No grip seen and the mouth open at least 35 % of the time before the approach → no event" would
   drop 6 of the 8 false prompts that remain after the phone veto and no real intake, on these clips. The margin
   is thin and was read off the same 33 clips, so it needs new footage first.
4. Keep the flat-palm contradiction; consider a longer hand-lost window for close cameras.

## 2. Accuracy before and after each change

Two ways of counting, because they move in opposite directions:

- **Honest-answer accuracy**: the patient gets a one-tap prompt on an `uncertain` event and answers truthfully, so
  only a missed intake is an error (a false prompt costs a question, not a wrong record).
- **Any-alert accuracy**: every false prompt also counts as an error.

| Stage (each row includes the rows above it) | Intakes alerted (of 20) | Auto-logged | False prompts (of 13) | False auto-logs | Honest-answer accuracy: all / real | Any-alert accuracy: all / real |
|---|---|---|---|---|---|---|
| Code in the running container today (`run15`) | 3 | 2 | 1 | 0 | 48 % / 55 % | 45 % / 55 % |
| + 0.5 s ownership grace (`F_branch`) | 9 | 2 | 2 | 0 | 67 % / 75 % | 61 % / 70 % |
| + depth model, threshold 0.8 (`I_depth364_t08`) | 9 | 2 | 2 | 0 | 67 % / 75 % | 61 % / 70 % |
| + phone veto, drop (`K_objects_drop`) | 9 | 2 | 1 | 0 | 67 % / 75 % | 64 % / 75 % |
| + hand-to-person rule with memory (`M_ownership`) | 13 | 1 | 9 | 0 | 79 % / 90 % | 52 % / 55 % |
| all together (`N_ownership_objects_drop`) | 13 | 1 | 8 | 0 | 79 % / 90 % | 55 % / 60 % |

"Real" is the 20 phone recordings of three people (11 took, 9 did not); the other 13 clips are stock footage.

What moved the numbers:

- The **grace** and the **ownership memory** moved recall, from 3 intakes noticed to 13. They fixed the monitor
  throwing frames away (a reset on one unowned frame; the crowd cap; a whole frame refused for one unclear
  hand; the patient's body lost for up to 2.5 s while the hand covers the face).
- **Depth** moved nothing: both false alarms are hands on the face, at the face's depth, like a real intake.
- The **phone veto** removed one prompt (the only clip with an object in the hand).
- The ownership memory also exposed the precision problem of section 1: once the detector gets to score every
  hand-at-mouth gesture, its hand-shape rules call most of them 0.48, real or not. That is why the any-alert
  accuracy falls while the honest-answer accuracy rises.
- No stage ever produced a **false auto-log**, the safety line that matters.

The remaining 7 missed intakes: `t_g1` and `t_a1` complete an event but are rejected because the mouth was
never seen open; the 5 synthetic clips have faces the detector never finds.

## 3. What the live webcam showed (4 November 2026)

Every gesture at the webcam ended at 0.48 with "no holding grip seen", "a palm covered or touched the mouth"
and "the hand was lost at the mouth": the natural pinch is read as a fist (rule 2 above), the knuckles near the
lips then count as a palm touch (rule 1), and at 30 to 40 cm from the camera the hand is huge and overlaps the
face, so the hand model loses it (rule 3). The live viewer (`harness/live_camera.py`) prints the failed rules
under each event and the server logs the grip numbers on every frame near the mouth.

## 4. Where everything is

- Server branches: `git -C C:\medcareai\MedAiCarePlus log --oneline intake-ownership-memory`.
- Harness, results and this document: `C:\pilldetector` (`REPORT.md`, `results/<run>/summary.json`,
  `results/panels/` for the six-panel stills and videos).
- Model files not committed: `models/depth/README.md` and `models/objects/README.md` in the server repo.
