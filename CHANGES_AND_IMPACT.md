# What was added to the pill-intake detector, and what each addition did to the accuracy

Date: 6 November 2026. System: MedAiCarePlus (`C:\medcareai\MedAiCarePlus`), four branches stacked on commit
`983a6ba`, none merged or deployed. Tested offline with the harness in `C:\pilldetector` on the 33 clips in
`C:\Users\Pearl\Downloads\pillintakeai`: 20 where the pill is taken and 13 where it is not. Every count in this
report was re-scored from `results/<run>/summary.json` on 6 November.

## 1. The short answer

Four things were added. Two are new models, the "lidar" and the COCO detector, and they changed almost nothing.
The other two are changes to the rule that decides whose hand is at the mouth, and they produced all of the gain.

| Addition | Intakes noticed (of 20) | False prompts (of 13) | Effect on pill intake detection |
|---|---|---|---|
| Before: the code running today | 3 | 1 | – |
| 1. Ownership grace (0.5 s) | 9 | 2 | 6 more intakes noticed, 1 more false prompt |
| 2. Depth model, the "lidar from the camera" | 9 | 2 | No verdict changed |
| 3. COCO object detector | 9 | 1 | Removes one false prompt, the phone call |
| 4. Hand-to-person rule with memory | 13 | 9 (8 with the phone veto) | 4 more intakes noticed, 7 more false prompts |

- If the patient answers the "did you take it?" prompt honestly, accuracy rose from **48 % to 79 %** (on the real
  phone recordings, from 55 % to 90 %).
- If every false prompt is counted as an error, accuracy went from 45 % to 55 %, with a peak of 64 % before the
  fourth addition.
- **No stage ever logged a dose that was not taken.** That is the safety line, and it held throughout.

Two notes on the names:

- **No lidar hardware was added.** A lidar is a laser sensor that measures distance. What was added is a depth
  model: software that estimates, from the ordinary camera picture, how near each pixel is. It gives a lidar-like
  reading without a new sensor, but only relative distances (nearer or farther), not centimetres.
- **COCO is a dataset, not a model.** It is a public collection of photos labelled with 80 everyday objects
  (phone, cup, bottle, toothbrush and so on). The detector added here is YOLOX, trained on COCO.

## 2. How the accuracy is counted

For each clip the system ends in one of three outcomes: it **auto-logs** the dose by itself (band `confirmed`),
it shows a **prompt** asking the patient to confirm (band `uncertain`), or it does **nothing**.

- **Honest-answer accuracy.** The patient answers every prompt truthfully. A false prompt then costs one
  needless question but not a wrong record, so the only error is an intake the system never noticed.
- **Any-alert accuracy.** Every false prompt also counts as an error. This measures how often the system
  bothers the patient for nothing.
- **False auto-logs.** A dose recorded although no pill was taken. This must stay at zero.

Clip names: `t_` means the pill was taken, `f_` means it was not. The 20 clips under `real/` are phone recordings
of three people (11 took, 9 did not); the other 13 are stock footage.

## 3. Accuracy after each addition

| Stage | Run | Intakes alerted | Auto-logged | False prompts | False auto-logs | Honest-answer: all / real | Any-alert: all / real |
|---|---|---|---|---|---|---|---|
| Code running today | `run15` | 3 of 20 | 2 | 1 of 13 | 0 | 48 % / 55 % | 45 % / 55 % |
| + ownership grace | `F_branch` | 9 of 20 | 2 | 2 of 13 | 0 | 67 % / 75 % | 61 % / 70 % |
| + depth model, threshold 0.8 | `I_depth364_t08`, `H_depth_live` | 9 of 20 | 2 | 2 of 13 | 0 | 67 % / 75 % | 61 % / 70 % |
| + object detector, phone makes a prompt | `J_objects_live` | 9 of 20 | 2 | 2 of 13 | 0 | 67 % / 75 % | 61 % / 70 % |
| + object detector, phone makes no event | `K_objects_drop` | 9 of 20 | 2 | 1 of 13 | 0 | 67 % / 75 % | 64 % / 75 % |
| + hand-to-person rule with memory | `M_ownership` | 13 of 20 | 1 | 9 of 13 | 0 | 79 % / 90 % | 52 % / 55 % |
| + memory and the phone veto together | `N_ownership_objects_drop` | 13 of 20 | 1 | 8 of 13 | 0 | 79 % / 90 % | 55 % / 60 % |

The object-detector and memory runs (`J` to `N`) were made with the depth model switched off, because it had
changed no verdict. A run with all four additions switched on at once was not made.

## 4. Each addition in detail

### 4.1 Ownership grace (branch `intake-ownership-grace`, commit `a0247d4`)

**What it is.** The monitor only scores a hand that it can tie to the verified patient's face and body. Before
this change, it reset the detector on the first frame where that tie failed. The tie fails most often at the
exact moment a hand crosses the face, so the detector saw the pill reach the mouth and then the event was thrown
away. Now the monitor waits 0.5 seconds before resetting. An event that crossed such a gap can only prompt, never
auto-log.

**Impact.** Intakes noticed went from 3 to 9. The six recovered clips are `1_a2`, `t_a3`, `t_g2`, `t_w3`,
`t_canva3` and `t_canva8`. One clip gained a false prompt: `f_w1`, a phone held to the face.

**Cost.** None. It is a rule change with no model.

### 4.2 Depth model, the "lidar from the camera" (branch `intake-depth`, commit `8ec9fab`)

**What it is.** Depth Anything V2 Small (99 MB, Apache-2.0 licence). For every pixel it estimates how near the
surface is. The detector turns that into one number per hand, called `front`: about 0 when the fingers are at
the depth of the face, about 0.3 when the hand is 20 cm in front of a face 80 cm away, negative behind the face.

**The rule.** If most readings taken while the hand is at the mouth say the hand is clearly in front of the face
(0.8 or more), the hand probably never touched the mouth, and the event can only prompt.

**Impact.** None. No verdict changed at the shipped threshold of 0.8, at either depth setting. A stricter
threshold of 0.25 was also tried (`G_depth364`): it removed both real auto-logs (`t_g4`, `t_canva4`) and no
false alarm, so it made things worse.

**Why it did not help.** The depth reading works as a sensor: in `t_g4` the hand reads 0.6 while approaching and
0.2 at the lips, and the hands of the people behind the patient read −0.6 to −0.7. But the false alarms on these
clips are hands that really are on the face:

| Event | `front` reading at the mouth |
|---|---|
| 9 real intakes | 0.13 to 0.48 |
| A cough behind the hand (`f_canva1`) | 0.16 |
| A phone held to the cheek (`f_w1`) | −0.07 |

A cough hand and a phone hand sit at the same depth as a pill hand. Depth can only pick out a hand that passes in
front of the face without touching it, and no clip contains that case. Real intakes even read a little higher,
because the fingers holding the pill are in front of the lips.

**Cost.** About 170 ms of CPU per depth frame at 266 pixels (340 ms at 364, 730 ms at 518), so it runs on every
third frame with a hand near the face, not on every frame.

**Verdict.** Leave the model file out of the deployment. Without the file the feature stays off and costs
nothing. It becomes worth testing again when there is footage of a hand waved in front of the face.

### 4.3 COCO object detector (branch `intake-objects`, commit `99ac403`)

**What it is.** YOLOX-S trained on COCO (36 MB, Apache-2.0 licence). It finds everyday objects in the frame, and
the detector checks whether one of them overlaps the hand at the mouth.

**Can it see the pill?** No. COCO has no pill class, and a pill is only a few pixels. Detecting a pill being
picked up would need new training data and a custom model. So this detector can never add a detection. It can
only remove one, by recognising things that are not a pill.

**The rule.** A phone, a remote or a toothbrush in the hand at the mouth, in at least half of the checked frames,
is a veto. With the default setting the event may prompt but never auto-log. With the `drop` setting it is no
event at all. A cup or a bottle is deliberately not a veto, because pills are taken with water.

**Impact.** One clip. The phone call (`f_w1`) is the only event in the 33 clips with an object in the hand: `cell
phone` was read on 2 of the 2 checked frames. With `drop`, that false prompt disappears and any-alert accuracy
rises from 61 % to 64 % (real recordings: 70 % to 75 %). With the default `prompt` setting no verdict changes,
because that clip was already a prompt. No real intake had a vetoed object in the hand, so the veto cost nothing.

**Model size matters.**

| Model | Time per frame | "cell phone" at the ear in `f_w1` | Result on the clips |
|---|---|---|---|
| YOLOX-S, 640 px | 170 ms | 0.68 and 0.80 | Sees the phone |
| YOLOX-Tiny, 416 px | 50 ms | 0.46 in one frame, missed in the other | Never reaches the 0.5 threshold (`L_objects_tiny_drop`) |
| YOLOX-Nano, 416 px | 20 ms | 0.25 and 0.35 | Too weak, and a false phone on a pill hand |

**Cost.** About 170 ms of CPU per checked frame, the same as the depth model, so it also runs on every third
frame with a hand near the face.

**Verdict.** Useful but narrow: it fixes exactly the "object held to the face" false alarm. Start with the
`prompt` setting. The risk of `drop` is a blister pack or pill box read as a phone, which would silence a real
intake; no clip tests that, so the risk is unmeasured.

### 4.4 Hand-to-person rule with memory (branch `intake-ownership-memory`, commit `c50e6cb`)

**What it is.** The old rule refused a whole frame when four or more bodies were visible, when one hand in the
frame was unclear, or when the pose model lost the patient's body, which happens while the hand covers the face.
The new rule has no crowd limit, skips only the unclear hand instead of the frame, treats two overlapping poses
as one person, and remembers: a hand confirmed as the patient's within the last 3 seconds stays theirs while it
moves smoothly, and the patient's body is carried by its shoulders for 2 seconds. An event that relies on memory
can only prompt, never auto-log.

**Impact on intakes.** Noticed intakes went from 9 to 13 (on the real recordings, from 6 to 9 of 11). Recovered:
`t_g3`, `t_w1`, `t_w2` and `t_canva1`. One auto-log (`t_canva4`) became a prompt, because its event used
remembered frames.

**Impact on false prompts.** They went from 2 to 9. Seven not-taken clips that produced nothing before now
produce a prompt: `f_a2`, `f_a3`, `f_g1`, `f_g2`, `f_g3`, `f_w2` and `f_canva4`.

**Why both moved.** The old rule was silencing these clips by accident, by refusing their frames. With the
refusals gone, the detector gets to score every gesture where a hand touches the face, and its hand-shape rules
cannot tell most of them from a pill: it rates 9 of the 13 real intakes and 8 of the 9 non-intakes at the same
0.48. This is the detector's own
weakness, exposed by the change, not caused by it. That is why honest-answer accuracy rises to 79 % while
any-alert accuracy falls to 52 %.

**Cost.** None. It is a rule change with no model.

### 4.5 Viewing tools (no effect on accuracy)

- `harness/panels.py` draws six panels for one frame: landmarks, whose hand it is, the depth map, the detected
  objects, the detector's stage, and the decision. Stills and videos are in `results/panels/`.
- `harness/live_camera.py` runs the same pipeline live on the webcam. It holds 22 to 24 frames per second with
  the depth and object models running in the background, and 28 without them.

## 5. What is still wrong

**Seven intakes are still missed.**

- `t_a1` and `t_g1`: the detector completes an event and then rejects it, because it never saw the mouth open.
- `t_canva2`, `t_canva5`, `t_canva7` and `t_google1`: no face was found in 37 % to 86 % of the frames. The faces
  are small, dim or cut off at the frame edge.
- `t_canva6`: the face is found, but no body pose is matched to it in 116 of 120 frames.

**Eight false prompts remain** after the phone veto. They are gestures that touch the face: a cough, a wipe,
talking with a hand near the mouth. Neither new model can remove them, for the reasons in sections 4.2 and 4.3.

**The detector's hand-shape rules are the bottleneck now.** The detector rates only 4 of the 13 noticed intakes
at 0.82, the band that can auto-log, and 3 of those 4 are then held at a prompt because their event crossed an
ownership gap or used remembered frames. So one intake is auto-logged. A natural pinch with a bent index finger
is read as a fist, and knuckles near the lips then count as a palm touch, which caps the event at 0.48. The live webcam test on 4 November showed the same thing: every gesture
ended at 0.48. The analysis and the proposed rule changes are in `RULES_AND_ACCURACY.md`.

## 6. Recommendation

1. **Do not deploy the depth model.** It costs 170 ms per frame and changes nothing on this footage.
2. **Deploy the object detector only with the `prompt` setting**, and only if 170 ms per checked frame is
   affordable on the server. Its measured benefit is one clip.
3. **The grace and the memory rule are where the value is**, and they need more footage before a merge, because
   they change safety behaviour and were built on 33 clips.
4. **Work on the detector's own rules next**: accept a bent-index pinch as a grip, require an open hand for a
   "palm touch", and test the mouth-timing rule (a pill-taker's mouth stays closed until the hand arrives). On
   these clips the mouth-timing rule would remove 6 of the 8 remaining false prompts and no real intake, which
   would lift any-alert accuracy to 73 %. It is not built, and its margin is thin.

## 7. Limits of these numbers

- 33 clips with one gesture each is a small set. One clip is 3 percentage points.
- The rules and thresholds were tuned while looking at these same clips, so new footage will score lower.
- Identity is a stand-in: the largest face in the frame is treated as the verified patient. Real face
  recognition can drop out while a hand covers the face, so live results may be worse.
- `real/1_a2.mp4` is counted as a taken pill. It is assumed to be the missing `t_a2`; its frames show a pill going
  to the mouth, but the label is not confirmed.
- The depth and object models were measured one at a time on top of the grace, not all together with the memory
  rule and depth switched on.

## 8. Where everything is

| Item | Location |
|---|---|
| Server branches (stacked, local only) | `intake-ownership-grace` `a0247d4`, `intake-depth` `8ec9fab`, `intake-objects` `99ac403`, `intake-ownership-memory` `c50e6cb` in `C:\medcareai\MedAiCarePlus` |
| Model files (not committed) | `models/depth/README.md` and `models/objects/README.md` in the server repo give the downloads and checksums |
| Full measurement report, with the commands to rerun | `C:\pilldetector\REPORT.md` |
| Opinion on the occlusion rules | `C:\pilldetector\RULES_AND_ACCURACY.md` |
| Per-clip results of every run | `C:\pilldetector\results\<run>\summary.json` |
| Six-panel stills and videos | `C:\pilldetector\results\panels\` |
| Server tests | 3654 passed and 1 failed on 3 November, on `intake-ownership-memory`; the one failure is a documentation check that also fails without these changes |
