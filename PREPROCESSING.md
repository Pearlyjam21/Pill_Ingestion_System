# Preprocessing before the landmark models: crop to the patient, and the DAViD alpha mask

Date: 17 November 2026. Question: can preprocessing help, by identifying the patient, cropping around them, and using
a foreground alpha mask so the models see only the person and not the background?

Method: the 99-clip eval (33 gestures, each in normal, dark and over-exposed light) was rerun with a preprocessing
step in front of the server's landmark models. The server code is the clean worktree `C:\medcareai\MedAiCarePlus-pillintake`
(`ea9150b`, the intake code merged in `fbce250`). Two research tracks, each re-checked by a skeptic, covered what is
published about cropping and masking before MediaPipe models.

## 1. The short answer

**Cropping to the patient helps, but only where the face is too small for the face model. Masking does not help:
not DAViD's mask of everyone, and not a mask that shows only the patient.**

| Preprocessing | Intakes caught (of 60) | False alerts (of 39) | Accuracy | False auto-logs |
|---|---|---|---|---|
| None (baseline, run `W0_baseline99`) | 43 | 11 | 71.7 % | 0 |
| Crop to the patient, every clip (`W1_crop99`) | 42 | 10 | 71.7 % | 0 |
| **Crop only when the face is hard to find** (adaptive) | **49** | **11** | **77.8 %** | **0** |
| Only the patient: the pose model's own mask (`W5_patientmask99`) | 44 | 10 | 73.7 % | **1** |
| Only the patient: DAViD's matte inside that mask (`W6_patientmatte99`) | 43 | 11 | 71.7 % | 0 |

- **Why the crop works where it works.** The server's face detector is BlazeFace short-range (128×128 input). Its
  model card rates it only for faces whose box is at least 20 % of the image side and within 2 m. Zooming onto the
  patient makes a small face big enough. In `t_canva7` the face was found in 41 of 120 frames without the crop and
  in 120 of 120 with it, and the intake was caught.
- **Why cropping every clip gains nothing.** On the phone recordings the patient already fills the frame, so the crop
  is only a ×1.05 to ×1.3 zoom. It adds no information there and only nudges borderline readings across thresholds
  that were fitted on uncropped frames: one intake rejected at 0.90 hidden mouth (the rule needs 0.95), one false
  alert dropped at 0.381 mouth-open (the rule cuts at 0.35). Net: −5 intakes and −1 false alert on the real clips.
- **The adaptive rule:** crop a clip only when the face model found the patient's face in fewer than half of the
  frames of its first 4 seconds. It crops 19 stock clips and none of the real recordings, recovers 6 missed intakes
  (`t_canva7` in all three lightings, `t_google1` in two, bright `t_canva2`) and adds no false alert. **The rule was
  chosen after the crop run**, so new footage may score lower. Any cut-off above 0.476 and up to 0.667 picks the
  same clips.
- **The DAViD alpha mask keeps every person.** It removed walls and furniture, but kept both people standing behind
  the patient, hands included (`results/preprocess_mask_example_t_g4.jpg`). It cannot show "only the patient".
- **The mask made verdicts worse.** On the 16 normal-light clips that finished before the run was stopped (section
  4), painting the background grey on every frame changed 3 verdicts, all for the worse: two new false alerts and one
  lost intake (13 of 16 correct to 10 of 16).
- **A mask that shows only the patient does not help either (section 5).** Per gesture, the changes go both ways
  (4 better and 3 or 4 worse; sign test p = 1.0). What it does change is whose hand the system thinks it is: with
  the people behind gone, fewer events are held at a prompt for an "ownership gap", so more of them are auto-logged.
  That helped 3 to 5 real intakes, and once it recorded a phone call (`f_w1`, bright) as a taken dose: the first
  false auto-log in any run of this project.
- **No step can touch the 11 false alerts.** Those are the patient's own hand on the patient's own face (a yawn,
  a phone call, a laugh). A crop or a mask that shows only the patient still shows exactly that.

## 2. How the crop was made

`harness/patient_crop.py` finds the patient once per clip, from the first 4 seconds (5 frames a second), before any
gesture. It is causal: nothing after those 4 seconds is used.

- **Patient = the largest face**, as in the eval's identity stand-in (live, face recognition picks the enrolled
  patient). If the face is found in at least 3 frames, the window is 6 face widths wide around the face, its top 0.4
  face heights above it, in the frame's own 16:9 shape.
- **No face: a person detector.** The server's YOLOX-S, class "person". The patient is the person box with the
  largest area × centrality, because a patient sits in front of the robot. The window is 1.3 person widths wide, from
  the top of the person.
- **The patient-finder matters as much as the crop.** A first version fell back on the widest body from the pose
  model. On the contact sheet it zoomed onto a person in the background in 2 of 3 clips (`f_canva2`, `t_canva7`).
  The person detector fixed both (`results/patient_boxes.jpg`).
- **The crop is cut at the robot camera's 1280 px width** and resized to the 640 px the models get, so a zoom adds
  real detail up to that resolution. Zoom is capped at ×3.

`harness/preprocess_eval.py` runs the harness's own `run_video`, unchanged, with this step in front of the landmark
engine. A clip without a crop window gets exactly the baseline's frames: all 14 such clips matched the baseline
frame for frame, which is why the adaptive result can be read off the two runs exactly
(`harness/preprocess_compare.py`).

## 3. What is still missed with the adaptive crop

11 intakes:

- `t_canva5` in all three lightings is cropped but still missed.
- `t_canva6` in all three lightings: the face is found, but no body or hand is tied to it, so it is not a
  face-size problem.
- `t_canva2` (normal and dark) and dark `t_google1`.
- Bright `t_a4`: the burnt-out hand is never detected.
- Dark `t_g2`: the approach times out.

A crop cannot add light, and it cannot recover a face cut off at the frame edge: both BlazeFace cards require 70 % of
the face box inside the image. Only re-aiming the robot's head can.

## 4. The DAViD alpha mask

`preprocess_eval.py --mode mask` computes DAViD's soft foreground matte (Base) on each 640 px frame and paints
everything that is not a person mid-grey: `frame × alpha + grey × (1 − alpha)`.

- **Partial result.** Run `W2_mask33` (a fresh matte on every frame, 33 normal-light clips) was stopped by the
  system's low-memory guard after 16 clips, and a 17th (`real/t_g1`) failed with an out-of-memory error. On the 16
  finished clips:

  | | Correct | Changed verdicts |
  |---|---|---|
  | Baseline, same 16 clips | 13 of 16 | – |
  | DAViD mask on every frame | 10 of 16 | `f_g2` none → prompt (new false alert), `f_w3` none → prompt (new false alert), `t_a1` prompt → none (lost intake) |

  With the background gone, more hands were tied to the patient (in `t_a1`, 16 frames rose to 70), and not all of
  them correctly.
- **The same mechanism shows at the detector level.** A research agent greyed out everything outside the patient's
  pose mask on 240 real frames. All palm detections outside the mask disappeared (422 to 0), but 26 % of the
  patient's own palm detections were lost (63 of 239), and new detections appeared near the face. The palm detector
  learned from photos with natural backgrounds, so a flat grey background is outside what it has seen.
- **Not run.** The realistic mask (one matte per 1.8 s, which is what the server's CPU affords: run `W3`) and
  crop-then-mask (`W4`) were stopped by the memory guard before starting. They were not restarted. A live mask
  would also lag the moving hand by about 27 frames, and the moving hand is the event being detected.
- **Cost.** 1.8 s per frame on the server's 4 CPU threads (`DAVID_RESEARCH.md` section 4.3). A full mask run held
  6 GB of Docker's 7.4 GB and took 26 cores.

## 5. A mask that shows only the patient

DAViD's matte keeps everyone, so two masks that keep only the patient were built and run on all 99 clips.

- **The pose model's own mask (`W5_patientmask99`).** The pose landmark model the robot and server already run has a
  fourth output, `Identity_2`: a 256×256 mask of the person it tracks, which the engine never reads. For the
  patient's pose (the one whose nose lies inside the patient's face box), it is warped back to the frame, and
  everything else is painted grey. A second engine on the untouched frame finds the patient, so the mask is the same
  frame's. That is an ideal, zero-lag mask; a live system would get one a frame or two old.
- **DAViD's matte, only inside the patient (`W6_patientmatte99`).** DAViD's matte multiplied by the patient's pose
  mask grown by 4 % of the frame width: DAViD's edges, the pose model's choice of person. The mattes were computed
  once on the GPU (`harness/david_matte_cache.py`, about 40 ms a frame), and the eval read them on the CPU, so the
  landmark models ran exactly as in the baseline. Each stored matte matched a fresh CPU matte for the same frame to
  within 0.014, against differences of up to 1.0 from the neighbouring frames' mattes, so they are aligned.
- **Checks.** Frames with no patient pose were left unmasked (26 % with the pose mask). An independent code review
  checked the warp, the mask's orientation, the choice of person and the thread safety, and found no bug that would
  invalidate the results. The flips were read per gesture with `harness/mask_flip_analysis.py`.

| | Intakes caught (of 60) | Intakes auto-logged | False prompts | False auto-logs | Accuracy | Gestures better / worse |
|---|---|---|---|---|---|---|
| Baseline | 43 | 9 | 11 | 0 | 71.7 % | – |
| Pose-model patient mask | 44 | 12 | 9 | **1** | 73.7 % | 4 / 3 (p = 1.0) |
| DAViD matte in the patient mask | 43 | 14 | 11 | 0 | 71.7 % | 4 / 4 (p = 1.0) |

- **No accuracy gain.** The 99 clips are 33 gestures in 3 lightings, so the gesture is the unit. The changes go both
  ways, and only one holds in more than one lighting: the yawn `f_g3` lost its false alert in 2 of 3 lightings with
  the pose mask (not with DAViD's). A two-sided sign test gives p = 1.0 for both masks.
- **What the masks change is whose hand it is.** With the people behind gone, the frames where the patient's hand was
  only carried by the ownership memory fell sharply (dark `t_w3`: 132 to 4 with DAViD's mask; the bright phone call
  `f_w1`: 160 to 43 with the pose mask). The
  policy holds at a prompt any event that relied on that memory (`ownership_gap_needs_confirmation`). Without the
  neighbours that hold stops firing, so more events are auto-logged: 3 more real intakes with the pose mask, 5 more
  with DAViD's.
- **That is also how the false auto-log happened.** With the pose mask, the bright copy of the phone call (`f_w1`)
  was recorded as a taken dose without a question, because the people behind had been the only reason it was held at
  a prompt. It is the first false auto-log in any run of this project. It did not recur with DAViD's matte, but the
  system is sensitive enough that it could: replaying one clip with mattes that differed by at most 1.4 % changed the
  trackers' state on 27 % of its frames.
- **The masks also damage some frames.** The code review found stretches where the masked frame lost the patient's
  own face (in dark clips especially), and a research probe found that greying everything outside the patient lost
  26 % of the patient's own palm detections.

So a mask that shows only the patient, from the pose model or from DAViD, does not make detection more accurate. It
makes the system more confident: that saves some questions after real intakes, and once it recorded a phone call.

Not run: the control the design review asked for (grey only the people behind and leave the room), and a version with
a mask one or two frames old. Neither can rescue the idea, since even the ideal mask brought no gain.

## 6. Better options than the DAViD mask

- **Use the pose model's per-person mask for ownership, if at all.** Painting pixels with it was tested in section 5
  and gave no gain. The research suggests a different use: decide whose hand it is (is the wrist inside the patient's
  mask?) and leave the pixels alone. Untested, and it would face the same trade-off: fewer ownership gaps means fewer
  holds at a prompt.
- **The full-range face detector.** BlazeFace full-range is rated down to faces 5 % of the image side and out to
  5 m, and Google lists auto-zoom and auto-framing as its intended uses. It may fix the small-face misses without any
  crop. Its input size must be confirmed first: the legacy graph feeds it 192×192, while the Tasks page says
  128×128. Untested.
- **Per-person segmenters are blocked by licence or speed.** YOLO-seg is AGPL-3.0 and needs an enterprise licence
  for healthcare and commercial use. Robust Video Matting is GPL-3.0. SAM 2 is about 2 s per frame on 6 laptop CPU
  threads (a third-party figure). None runs at video rate on the robot's Raspberry Pi.

## 7. Where a crop would live on the robot

On the robot path the landmarks run on the robot, on a fixed 4:3 centre crop of the 1280×720 frame scaled to
640×480. So the robot already crops; the change is where that window sits and how big it is.

- **Small faces are likely a bigger problem live than on the clips.** With the robot's 102° lens, a face 1 m away is
  about 8 % of the 640×480 frame (pinhole estimate), well under the short-range detector's 20 %.
- **On-robot patient finding is the hard part.** Community figures put a nano detector at about 3 frames per second
  on an overclocked Raspberry Pi 4 running nothing else; the robot's stock CM4 is slower and already busy. But the window needs updating only every few seconds, and the server already receives two
  snapshots a second for face recognition, so it could choose the window and send it back.
- **libcamera's ScalerCrop** can crop on the sensor itself, in more pixels than the 1280×720 stream. It crops the
  whole stream, though, so finding a patient who moves out of the window needs a periodic full view.

## 8. Recommendation

1. **Do not add a mask.** DAViD's keeps every person, made 3 of 16 verdicts worse, and costs 1.8 s a frame on the
   CPU (40 ms on the laptop's GPU). A mask that shows only the patient brought no accuracy gain either, and it
   removed a safety hold that the people behind happened to trigger. If fewer prompts after real intakes is the goal,
   that is a policy question (when an ownership gap should still allow an auto-log), to be weighed against the false
   auto-log it produced.
2. **Use an adaptive patient crop, and test it on footage from the robot first.** The gain comes from faces too small
   for the short-range face detector, which the robot's wide lens makes more likely. Find the patient with face
   recognition, or with a person detector when the face is not found, and crop only when the face is hard to find.
   Test the full-range face detector alongside it: it may give the same gain with no crop.
3. **For the false alerts, look elsewhere.** No preprocessing reaches a patient's own hand on their own face; that
   remains the job of the gesture rules (and of the cooperative pill check in `DAVID_RESEARCH.md`).

## 9. Limits

- The adaptive cut-off was chosen after seeing the crop results. The 6 recovered intakes are 3 distinct gestures, two
  of them counted in more than one lighting.
- The crop window is fixed per clip. A patient who moves out of it would be lost; a live version needs a periodic
  full-frame check.
- The DAViD mask-of-everyone result is partial: 16 of 33 clips, one lighting.
- The patient-only masks were ideal (the same frame's, zero lag) and left 26 % of frames unmasked.
- The pipeline is chaotic at the margins: a 1.4 % change in a mask changed the trackers' state on 27 % of a clip's
  frames. Single-lighting flips in any of these runs are noise.
- The stock clips' stand-in patients are AI-generated scenes. The robot's real camera geometry was not tested.

## 10. Files

| Item | Location |
|---|---|
| Patient windows and contact sheet | `harness/patient_crop.py` → `results/patient_boxes.json`, `results/patient_boxes.jpg`; adaptive subset `results/patient_boxes_adaptive.json` |
| Eval with preprocessing | `harness/preprocess_eval.py` (`--mode crop`, `mask`, `cropmask`, `patientmask`, `patientmatte`, `neighbourmask`; `--matte-cache`, `--resume`) |
| DAViD mattes for every eval frame, computed on the GPU | `harness/david_matte_cache.py` → `results/david_mattes/` (364 MB) |
| Scores, including the adaptive crop and the partial mask run | `harness/preprocess_compare.py` |
| Flips per gesture, by masked share and cause | `harness/mask_flip_analysis.py results/<run>` |
| Runs | `results/W0_baseline99`, `W1_crop99`, `W2_mask33` (partial), `W5_patientmask99`, `W6_patientmatte99`, with their `.log` files |
| Masked-frame example | `results/preprocess_mask_example_t_g4.jpg` |
