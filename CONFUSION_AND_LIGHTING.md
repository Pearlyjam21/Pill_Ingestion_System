# Pill-intake detector: confusion matrices on 99 clips, with dark and over-exposed copies

Date: 8 November 2026 (overnight run). System: `C:\medcareai\MedAiCarePlus`, new worktree
`C:\medcareai\MedAiCarePlus-intake` on local branch `intake-mouth-timing` (from `intake-ownership-memory`;
**uncommitted, not merged, not deployed**). Harness: `C:\pilldetector\harness`. Figure:
`C:\pilldetector\results\confusion_matrix.png`.

## 1. The short answer

| | Before (branch `intake-ownership-memory`) | After (two mouth rules) |
|---|---|---|
| Accuracy, all 99 clips | **52.5 %** | **71.7 %** |
| Normal light / dark / bright (33 each) | 51.5 % / 48.5 % / 57.6 % | 75.8 % / 66.7 % / 72.7 % |
| Real phone recordings (60) / stock clips (39) | 55.0 % / 48.7 % | 80.0 % / 59.0 % |
| Intakes alerted (of 60) | 37 | 43 |
| False alerts (of 39 not-taken clips) | 24 | 11 |
| False auto-logs (a dose recorded that was not taken) | 0 | 0 |

- **The goal (above 70 %) is met overall, by a small margin.** Re-choosing the two thresholds without each held-out
  gesture gives **70.7 %** (section 5). Dark light alone stays under 70 % (66.7 %).
- Accuracy here is strict: a clip counts as "predicted took" when the system auto-logs **or** prompts the patient;
  every false prompt is an error. With the optional phone veto also on, it is 73.7 % (section 4).
- "Before" is the newest intake branch, not the code in the stopped `medcareai2-app-1` container, which scored 45 %
  on the original 33 clips (`CHANGES_AND_IMPACT.md`).

## 2. The dataset edit: dark and over-exposed copies

Every one of the 33 clips got two copies in `C:\Users\Pearl\Downloads\pillintakeai\lighting\` (`dark/`, `bright/`;
same file names, so the same `t_`/`f_` labels). The dataset is now 99 clips: 60 took, 39 did not.

- **Dark:** 3 stops less light (1/8) in linear light, plus camera sensor noise (shot noise and a read-noise floor).
- **Bright:** 1.5 stops more light (2.8x), each channel clipped at white, so skin and shirts burn out.
- Only the lighting changes: resolution, every frame's timestamp and the frame count match the original (checked).
  Made by `harness/make_lighting_variants.py`; details in `lighting/README.md`.

What lighting does to the old code: the phone recordings keep a face in every frame in all three lightings, and only
a few verdicts flip. The stock clips already lose the face in 37-86 % of frames in normal light, and dark or bright
pushes several to 99-100 %. The main problem was never the lighting; it was false prompts on gestures that touch
the face.

## 3. What changed (two rules in `app/services/intake_temporal.py`)

1. **The mouth before the approach.** A pill-taker's mouth stays closed until the hand arrives; a cough, a yawn,
   a wipe or talking with a hand near the face has it open already. If no holding grip is seen and the mouth was
   open in 35 % or more of the face readings in the 1.5 s before the hand started to move, the gesture is no event
   (`mouth_open_before_approach_rejected`). It removed 13 false alerts (24 to 11) and no intake.
2. **A mouth the hand hides is not a closed mouth.** The old code threw away any gesture whose mouth was never seen
   open. In `t_a1` and `t_g1` (all three lightings) the hand covered the mouth completely (occlusion 1.0), so the
   face model guessed "closed" and two real intakes were lost. Now, with peak mouth occlusion at 0.95 or more, the
   gesture goes on, and it can only prompt, never auto-log. It recovered those 6 clips and added no false alert:
   the one not-taken gesture that also hid the mouth had its mouth open before the approach, so rule 1 rejects it.

The pipeline now takes the face's mouth reading on every frame (`process(..., mouth_open=)`, passed by
`intake_detection.py`) and keeps 3 s of them. 12 new tests (`tests/test_mouth_before_approach.py`); 80 intake tests
pass. `docs/MODELS.md` section 7.3 is updated.

## 4. Every configuration measured (all 99 clips)

| Run | What | Accuracy | TP / FN / FP / TN | False auto-logs |
|---|---|---|---|---|
| `P_baseline99` | branch `intake-ownership-memory` as is | 52.5 % | 37 / 23 / 24 / 15 | 0 |
| `Q_mouth99` | + rule 1 (mouth before the approach) | 65.7 % | 37 / 23 / 11 / 28 | 0 |
| **`S_mouth_covered99`** | **+ rule 2 (hidden mouth): the result** | **71.7 %** | **43 / 17 / 11 / 28** | **0** |
| `T_mouth_covered_phone_drop99` | + COCO phone veto, `INTAKE_OBJECT_VETO=drop` | 73.7 % | 43 / 17 / 9 / 30 | 0 |
| `U_mouth_covered_darkstretch99` | + contrast stretch of dark frames | 70.7 % | 42 / 18 / 11 / 28 | **1** |
| `V_final_check99` | the worktree as left (after the stretch was removed) | 71.7 % | 43 / 17 / 11 / 28 | 0 |

`V_final_check99` gives the same verdict as `S_mouth_covered99` on every one of the 99 clips (the harness is
deterministic), so the code in the worktree is the code that was measured.

- **Phone veto:** removes the phone call (`f_w1`) in normal and bright light; in the dark copy the phone is not
  recognised. It needs the 36 MB YOLOX-S file and costs about 170 ms per checked frame, and `drop` would silence a
  real intake if a blister pack were read as a phone (untested). An option, not a default.
- **Dark-frame stretch: rejected and removed.** The exposure probe (`results/exposure_probe.json`) showed an
  auto-contrast stretch raising hand detection on dark phone recordings (`f_w3` 68 to 98 % of frames), but in the
  full run it lost two intakes and auto-logged the dark phone call: more hands found is not better decisions. A
  gamma correction was worse, and nothing helps the bright copies (the burnt-out skin is gone).

## 5. How much of this is fitted to these clips

- Both thresholds were read off these clips (the 0.35 from the earlier traces of the 33 originals, the 0.95 from
  the rejected events of this night's runs). The dark and bright copies are the same 33 gestures, so they test
  robustness to light, not new people.
- **Leave-one-gesture-out** (`harness/loocv_thresholds.py`): each original clip and its two copies are held out
  together, the thresholds are chosen on the other 32 gestures and the held-out three are scored. Its replay of the
  run's candidates reproduces the run exactly (71.7 %); held out, it gives **70.7 %** (70 of 99). The fold choices
  were stable (an open-before threshold of 0.25 in 32 of 33 folds).
- One clip is 1 percentage point. The margin over 70 % is one or two clips, so new footage may well land under it.

## 6. What still goes wrong (run `S_mouth_covered99`)

- **17 missed intakes.** 15 are five stock clips in all three lightings (`t_canva2`, `t_canva5`, `t_canva7`,
  `t_google1`: no face in 26-100 % of frames; `t_canva6`: the face is found but no body or hand is tied to it),
  which no rule can fix; bright `t_a4` (the burnt-out hand is never detected); dark `t_g2` (the approach times out
  before contact). Every phone recording is now alerted in every lighting except those two.
- **11 false alerts.** `f_g3` in all three lightings (its mouth is closed before the approach, like a real intake),
  `f_w1` the phone call (three lightings), `f_w2` (open-before 0.27-0.32, just under the threshold), and dark
  `f_a3`, dark `f_w3` and bright `f_canva4` (`f_a3` and `f_canva4` showed a grip, which exempts them from rule 1).
- **Auto-logs stay rare:** 5 of 60 intakes auto-log; everything else is a prompt the patient answers.

## 7. Where everything is

| Item | Location |
|---|---|
| Code (uncommitted) | `C:\medcareai\MedAiCarePlus-intake`: `app/services/intake_temporal.py`, `app/services/intake_detection.py`, `tests/test_mouth_before_approach.py`, `docs/MODELS.md` |
| Lighting copies | `C:\Users\Pearl\Downloads\pillintakeai\lighting\` (66 clips, 1.3 GB) |
| Confusion matrices | `results/confusion_matrix.png`; per run `results/<run>/confusion.json` |
| Scripts | `harness/make_lighting_variants.py`, `confusion.py`, `confusion_figure.py`, `exposure_probe.py`, `loocv_thresholds.py`; `run_intake_eval.py` now also records rejected events |

Rerun:

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "C:/medcareai/MedAiCarePlus-intake:/src:ro" \
  -v "C:/Users/Pearl/Downloads/pillintakeai:/data:ro" -v "C:/pilldetector:/work" -w /work \
  --entrypoint python medcareai2-app -I -B /work/harness/run_intake_eval.py \
  --data /data --out /work/results/new_run --fps 15 --width 640 --workers 8
python harness/confusion.py results/P_baseline99 results/new_run
python harness/confusion_figure.py results/P_baseline99 results/new_run results/confusion_matrix.png "Before" "After"
python harness/loocv_thresholds.py results/new_run
```
