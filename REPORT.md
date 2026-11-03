# Pill-intake system test: MedAiCarePlus on the `pillintakeai` clips

Date: 2026-11-03. System tested: `C:\medcareai\MedAiCarePlus` (commit `983a6ba`). Its intake code is byte-identical to the
running `medcareai2-app-1` container (SHA-256 checked for `intake_detection.py`, `intake_temporal.py`,
`intake_detection_style.py`, `monitor_service.py`, `intake_v1/policy.py`, `intake_v1/config.py` and `landmarks/*`).
The GitHub repo `Pearlyjam21/Pill_Ingestion_Classification` is an older snapshot of the same project. Its
`ACCURACY_COMPARISON_REPORT.md` states that the new system "has never been formally evaluated on the test video suite",
so this is the first measured result.

## Result

**As deployed, the system is safe but nearly blind on this dataset.** Of the 20 clips where the pill was taken, it
auto-logged 2 and prompted on 1. Of the 13 clips where it was not taken, it never auto-logged and prompted once (a cough
behind a hand).

| Clips | Auto-logged (`confirmed`) | Prompt (`uncertain`) | Nothing |
|---|---|---|---|
| Took the pill (20) | 2: `t_g4`, `t_canva4` | 1: `t_a4` | 17 |
| Did not take it (13) | 0 | 1: `f_canva1` | 12 |
| Real recordings only: took (11) / not taken (9) | 1 / 0 | 1 / 0 | 9 / 9 |
| Synthetic (Canva, Google): took (9) / not taken (4) | 1 / 0 | 0 / 1 | 8 / 3 |

All four detections fire at the actual hand-to-mouth moment (checked on frames: `results/frames/events4.jpg`).

## Why it misses (the 17 missed intakes)

1. **9 clips: the detector saw the pill reach the mouth, then the monitor threw the event away.**
   This happened in `1_a2`, `t_a3`, `t_g2`, `t_g3`, `t_w1`, `t_w2`, `t_w3`, `t_canva3` and `t_canva8`.
   `MonitorRegistry.landmarks` (`app/services/monitor_service.py:571-577`) resets the detector on the *first* frame
   where `select_owned_observations` can't tie a hand and body to the patient's face during an active stage.
   This happens at exactly the moment a hand crosses the face. The trigger is a hand/wrist association that is
   ambiguous for one frame, no body matched to the face, or 4+ bodies detected. The temporal pipeline already
   tolerates missing hands (0.55 s occlusion grace, 0.65 s track grace), but the monitor's reset pre-empts that
   tolerance. A typical trace: approach, then at-mouth for 0.5–2.6 s, then 1–2 unowned frames, then recalibration,
   and the event is lost.
2. **6 synthetic clips: the patient was effectively never scored.**
   - In `t_canva2`, `t_canva7`, `t_google1` (and the negatives `f_canva2`, `f_canva3`), no face was found in 50–86% of
     frames. These faces are small, dimly lit, or cut off at the frame edge.
   - In `t_canva5` and `t_canva6`, no body pose matched the face.
   - In `t_canva1`, 4 bodies were detected during the pill. `select_owned_observations` refuses frames with 4 or more
     poses or faces, so a scene with an audience is fail-closed.
3. **1 clip (`t_g1`): the hand never got tied to the patient's body.** The patient was owned in 79% of frames, but a
   hand was attached in only 7%.
4. **1 clip (`t_a1`): the detector itself rejected the event** as `closed_mouth_sequence_rejected`.

When the detector does complete an event, it is strict. Every event scored either 0.82 (a "coherent delivery",
auto-logged) or 0.48 (an "ambiguous or occluded sequence", a prompt). Only clear pinch-grip deliveries with a visible
withdrawal reached 0.82.

## Sensitivity and counterfactual runs

| Run | Took: auto-logged | Took: any alert | Not taken: auto-logged | Not taken: any alert |
|---|---|---|---|---|
| **Baseline**: 15 fps (the browser's landmark rate), 640 px | 2/20 | 3/20 | 0/13 | 1/13 |
| Baseline repeated | identical, clip for clip (deterministic) | | | |
| 1280 px | 1/20 | 3/20 | 0/13 | 2/13 |
| Native frame rate (24–30 fps) | 1/20 | 5/20 | 0/13 | 3/13 |
| *Experiment:* reset only after 0.55 s without ownership | 4/20 | 11/20 | **1/13** (`f_w1`) | 4/13 |
| *Experiment:* reset only after 0.85 s without ownership | same as 0.55 s | | | |
| *Estimate:* 0.55 s grace, and an event spanning an ownership gap can only prompt | 2/20 | 11/20 | 0/13 | 4/13 |

- The low recall is not an artifact of resolution or frame rate. Individual borderline clips do flip between runs
  (`t_canva4` loses its auto-log at 1280 px), so single-clip outcomes are fragile.
- The grace window recovers 8 of the 9 events killed by the reset. However, `f_w1` then auto-logs a phone being moved
  across the mouth (`results/frames/ev_f_w1.jpg`): the immediate reset was also accidentally filtering false events.
- The last row is computed offline from the 0.55 s traces, not from a run of modified code. It keeps zero false
  auto-logs on this set while raising prompts on real intakes from 1 to 9, at the cost of 3 more false prompts.

## The change, made on branch `intake-ownership-grace` (3 Nov 2026)

Implemented in MedAiCarePlus (not merged, not deployed):

- `app/services/monitor_service.py`: `OWNERSHIP_GRACE_SECONDS = 0.5`. A gap in the patient's hand ownership during
  an active detector stage no longer resets the detector on its first frame; the reset happens once the gap has
  lasted 0.5 s on the packets' capture clock. The detector never sees the gap's frames. An owned frame ends the gap
  and the event goes on, flagged `event_ownership_gap`.
- `app/intake_v1/policy.py`: a new `ownership_gap` input. An event that crossed a gap is capped at `uncertain` in
  every mode (`ownership_gap_needs_confirmation`; `ownership_gap_blocks_auto_confirm` in autonomous mode), so it can
  prompt but never auto-log. The policy still never upgrades a band.
- Tests: `tests/test_intake_policy.py` (new) and three cases in `tests/test_candidate_rearm.py` (a short gap keeps
  the event and blocks the auto-commit; a long gap resets once with its stage; the identity gate now waits the grace).
- `docs/MODELS.md` section 6 updated.

Measured with the same harness, no `--grace` flag (`results/F_branch`):

| Run | Took: auto-logged | Took: any alert | Not taken: auto-logged | Not taken: any alert |
|---|---|---|---|---|
| Deployed code (baseline) | 2/20 | 3/20 | 0/13 | 1/13 |
| **Branch** | 2/20 | **9/20** | 0/13 | 2/13 |
| Real recordings only: baseline → branch | 1/11 → 1/11 | 2/11 → 6/11 | 0/9 → 0/9 | 0/9 → 1/9 |

The 6 newly alerted intakes are `1_a2`, `t_a3`, `t_g2`, `t_w3`, `t_canva3`, `t_canva8`; `t_w3` and `t_canva3` were
rated `confirmed` by the detector and capped to a prompt by the new rule. The one new false prompt is `f_w1` (a phone
moved across the mouth), which the plain grace experiment had auto-logged. The branch alerts on fewer clips than the
0.55 s experiment (9 vs 11) because the grace is 0.5 s and the detector session is now really reset at the end of a
long gap, where the experiment only deferred it.

Still missed: `t_a1` (closed mouth), `t_g1` (hand never tied to the body), `t_w1`, `t_w2` (gaps longer than 0.5 s),
and the 6 synthetic clips where the face or body is not found at all. Those need more footage, not threshold tuning.

The change alters safety behaviour and was built from 33 clips; validate on more recordings before merging.

## Camera depth, made on branch `intake-depth` (3 Nov 2026): measured, no gain

The next request was "camera depth perception": a model that predicts distance from the one camera, as a lidar
would. Implemented in MedAiCarePlus on branch `intake-depth` (commit `8ec9fab`, on top of the grace branch; not
merged, not deployed):

- **Model:** Depth Anything V2 Small (`onnx-community/depth-anything-v2-small`, fp32 ONNX, Apache-2.0, 99 MB; not
  committed, `models/depth/README.md` has the download and SHA-256, which `LandmarkService` checks). Per pixel it
  predicts relative inverse depth: larger is nearer, with an unknown scale and offset per frame.
- **The reading** (`app/services/landmarks/depth.py`): per hand, `front` = (disparity on the finger − disparity of
  the face) / disparity of the face. The face reference is the median of the face box with every hand's box cut
  out, so a hand over the mouth never becomes its own reference; the finger is sampled a little back from the
  fingertip nearest the mouth. About 0 at the lips, about 0.3 for a hand 20 cm in front of a face 80 cm away,
  negative behind the face. The engine runs the model beside the landmark trackers on the frames after one with a
  hand near a face, every `DEPTH_EVERY` (3) frames, at `DEPTH_INPUT_SIZE` (266 px): about 170 ms per depth frame
  in the container, 340 ms at 364 px, 730 ms at 518 px, so it can't run on every frame live.
- **The rule:** the temporal pipeline counts the contact-zone readings at or above `depth_front_threshold`; with
  at least 2 readings of which 60 % or more say "in front", the event is `depth_no_contact`, and the policy caps
  it at `uncertain` (a prompt, never an auto-log) in every mode. Without the model file nothing changes. Covered
  by 19 new tests (`tests/test_hand_depth.py`, one in `tests/test_candidate_rearm.py`).

Measured with the harness (`--depth`), the detector's own readings kept in the traces:

| Run | Depth settings | Took: auto-logged / any alert | Not taken: auto-logged / any alert |
|---|---|---|---|
| Grace branch, no depth (`F_branch`) | – | 2/20, 9/20 | 0/13, 2/13 |
| `G_depth364`: 364 px, every near-face frame, threshold 0.25 | depth on 56 % of frames | **0/20**, 9/20 | 0/13, 2/13 |
| `I_depth364_t08`: the same at the shipped threshold 0.8 | depth on 56 % of frames | 2/20, 9/20 | 0/13, 2/13 |
| `H_depth_live`: 266 px, every 3rd frame (the live defaults), 0.8 | depth on 18 % of frames | 2/20, 9/20 | 0/13, 2/13 |

What the model read, as the median `front` over each event's contact frames (`I_depth364_t08`;
`harness/depth_analysis.py` prints every clip):

| Events | Clips | Reading |
|---|---|---|
| Real intakes (9 events) | `1_a2`, `t_a3`, `t_a4`, `t_g2`, `t_g4`, `t_w3`, `t_canva3`, `t_canva4`, `t_canva8` | 0.13 to 0.48 (`t_g4` 0.48 and `t_canva4` 0.28 are the two auto-logs) |
| A cough behind the hand | `f_canva1` | 0.16 |
| A phone held to the cheek | `f_w1` | −0.07 |

- The reading behaves like a depth sensor. In `t_g4` the hand reads 0.6 while approaching and 0.2 once at the
  lips, and the hands of the two people behind the patient read −0.6 to −0.7 (`results/frames/depth_t_g4.jpg`;
  also `depth_f_w1.jpg` and `depth_t_canva3.jpg`, rendered by `harness/depth_frame.py`).
- It cannot separate these false alarms from real intakes, because both false alarms are hands *on* the face:
  the cough has the hand on the mouth and the phone call has the hand on the cheek, at the face's depth. Depth
  only tells a hand *in front of* the face apart, and no clip has such a false alarm. Real intakes even read
  higher, because the fingers carrying the pill are in front of the lips during the first contact frames, and
  the phone camera is close (40 to 60 cm), where a few centimetres are a large fraction of the distance.
- So any threshold that catches the false alarms vetoes real intakes first: 0.25 removed both real auto-logs and
  no false alarm. The shipped 0.8 cannot veto a real contact and changes no verdict on these clips.
- Recommendation: leave the model file out of the deployment (hand depth stays off, no CPU cost) until there is
  footage of the one case it addresses, a hand passing between the camera and the face without touching it. The
  remaining misses (faces and bodies not found, a hand not tied to the body, ownership gaps longer than 0.5 s)
  are not depth problems.

## What the hand holds, made on branch `intake-objects` (3 Nov 2026): the phone call becomes a prompt or nothing

Asked next: an RGB object detector, so a phone at the face is not treated as an intake. Implemented in MedAiCarePlus
on branch `intake-objects` (commit `99ac403`, on top of the depth branch; not merged, not deployed):

- **Model:** YOLOX from Megvii's release 0.1.1rc0 (Apache-2.0), COCO-trained: `yolox_s.onnx` (640 px, 36 MB) by
  default, `yolox_tiny.onnx` (416 px) accepted too; not committed, `models/objects/README.md` has the downloads and
  the SHA-256 the loader checks. A COCO detector has no pill class and a pill is a few pixels, so it can only ever
  remove alerts: it knows the things that are not a pill (phone, remote, toothbrush, cup, bottle, glass, bowl,
  cutlery, scissors, hair drier, book, the `WATCHED` set).
- **The reading** (`app/services/landmarks/objects.py`): the YOLOX ONNX demo's pre- and post-processing (letterbox
  with 114, BGR 0-255, cell offsets and strides, objectness × class, class-agnostic NMS at 0.45), threshold 0.5, and
  `held_objects`: each hand's box (grown 25 %) against each object's box, an overlap of 30 % of the smaller box
  counts. The engine runs it like the depth model: beside the trackers, on the frames after one with a hand near a
  face, every `OBJECT_EVERY` (3) frames, on the whole frame. Cost in the container (4 threads): yolox_s about 170 ms,
  tiny about 50 ms, nano about 20 ms.
- **The rule:** the temporal pipeline reports the label seen in at least half of the checked contact-zone
  observations (`object_in_hand`, at least 2 of them). The policy treats `cell phone`, `remote` and `toothbrush`
  (`INTAKE_OBJECT_VETO_LABELS`) as a veto: with `INTAKE_OBJECT_VETO=prompt` (the default) the event may prompt, never
  auto-log; with `drop` it is no event, in every mode. A cup or a bottle is deliberately not a veto, since pills are
  taken with water. Without the model file nothing changes. 15 new tests (`tests/test_hand_objects.py`, one in
  `tests/test_candidate_rearm.py`).

Which model sees the phone (single frames of `f_w1`, probe before the integration):

| Model | Input | Time | "cell phone" at the ear |
|---|---|---|---|
| yolox_s | 640 | 170 ms | 0.68 and 0.80 |
| yolox_tiny | 416 | 50 ms | 0.46 in one frame, missed in the other |
| yolox_nano | 416 | 20 ms | 0.25 and 0.35, and a false phone (0.19) on a pill hand in `t_canva3` |

Measured with the harness (`--objects`), live cadence (every 3rd near-face frame, 809 of 4402 frames checked):

| Run | Took: auto-logged / any alert | Not taken: auto-logged / any alert | Verdicts changed |
|---|---|---|---|
| Grace branch, no detector (`F_branch`) | 2/20, 9/20 | 0/13, 2/13 | – |
| `J_objects_live`: yolox_s, prompt veto (the default) | 2/20, 9/20 | 0/13, 2/13 | none (`f_w1` stays a prompt, now also for the phone) |
| `K_objects_drop`: yolox_s, drop veto | 2/20, 9/20 | 0/13, **1/13** | `f_w1` → no event |
| `L_objects_tiny_drop`: yolox_tiny, drop veto | 2/20, 9/20 | 0/13, 2/13 | none: tiny never scored the phone at 0.5 on the contact frames |

- The phone call (`f_w1`) is the only event in the 33 clips with an object in the hand: `cell phone` on 2 of 2
  checked contact frames (`results/frames/objects_f_w1.jpg`, rendered by `harness/objects_frame.py`). The cough
  (`f_canva1`) has nothing in the hand and stays a prompt. No real intake had any WATCHED object in the delivering
  hand, so the veto cost nothing here.
- Accuracy, counting any alert as a detection: 61 % → 64 % (21 of 33) with the drop veto; on the real recordings
  70 % → 75 % (15 of 20). With an honest patient answering the prompts, the accuracy stays 67 % (75 % real), since a
  prompt answered "no" was already the right outcome. All 11 errors are still missed intakes.
- Which veto to ship is a product choice. `drop` removes a needless question; `prompt` keeps a question that costs
  nothing. The risk of `drop` is a false `cell phone` on something phone-shaped in the delivering hand (a blister
  pack, a pill box), which would silence a real intake: no clip here has one, so that risk is unmeasured. Starting
  with `prompt` and reading the `object_in_hand` evidence on real doses before switching is the cautious path.
- The tiny model is not good enough for this at threshold 0.5; the small one costs 170 ms per checked frame, the same
  as the depth model, so the live path runs it every 3rd near-face frame.

## Tying the hand to the person, made on branch `intake-ownership-memory` (3 Nov 2026): recall up, the detector's own precision exposed

The request: the hand-to-body rule must tie the hand to the patient even in a crowd, instead of refusing the frame.
Implemented in MedAiCarePlus on branch `intake-ownership-memory` (on top of the object branch; not merged, not
deployed), after dumping the per-frame geometry of the four crowd-missed clips (`harness/ownership_frame.py`
renders a frame, `results/frames/own_*.jpg`):

- **What actually failed**, frame by frame: in `t_w2` the pose model loses the patient's body for 2.5 s exactly
  while her hand is at the mouth (the hand over the face breaks the pose), and before that her wrists drop below
  the visibility floor. In `t_w1` a neighbour's wrist lands a little nearer the hand than the patient's own, so
  the hand is given to the neighbour for 0.5 s. In `t_g3` one far-off hand (the left neighbour's, equidistant
  from two wrists) was ambiguous, and the old rule threw the whole frame away, including the patient's other hand
  at the mouth. In `t_w1` a fourth, duplicate pose on the patient tripped the crowd cap. In `t_g1` the hands at
  mouth height mostly are the neighbours' (the pose wrists are right), and the patient's own gesture is then lost
  by the hand tracker at the mouth.
- **The new rule** (`select_owned_observations`, `OwnershipMemory`): no crowd cap; two poses whose noses are
  within 0.25 face widths are one person; an unclear hand is skipped on its own, not the frame; and a memory per
  session carries a hand confirmed within the last 3 s while it moves on smoothly (0.06 + 0.4 × seconds since
  last seen), and the patient's body by its shoulders for 2 s when no nose is in the face box. A hand carried
  when a neighbour's wrist won it by little (at least 0.04 and half the patient's distance) stays the patient's; a
  neighbour's wrist right on the hand's root does not. Every frame that rests on memory is `carried`, and an event
  that uses one may prompt, never auto-log (the existing ownership-gap cap). 14 new tests (`tests/test_ownership.py`,
  one in `test_candidate_rearm.py`); the old crowd test in `test_monitor_backend.py` rewritten to the new rule.

Measured (no depth; `N` adds the object detector with the drop veto):

| Run | Took: auto-logged / any alert | Not taken: auto-logged / any alert | Real recordings: any alert took / not taken |
|---|---|---|---|
| Grace branch (`F_branch`) | 2/20, 9/20 | 0/13, 2/13 | 6/11, 1/9 |
| `M_ownership`: the new rule | 1/20, **13/20** | 0/13, **9/13** | **9/11**, **7/9** |
| `N_ownership_objects_drop`: + phone veto | 1/20, 13/20 | 0/13, 8/13 | 9/11, 6/9 |

- **Recovered:** `t_g3`, `t_w1`, `t_w2` (the three crowd misses) and `t_canva1` (the 4-bodies clip). `t_canva4` lost
  its auto-log to a prompt because its event used carried frames (the cap, by design). `t_g1` and `t_a1` now reach
  a completed event but are rejected as closed-mouth sequences; the 5 synthetic misses are faces not found.
- **The cost:** 7 not-taken clips that made nothing before now make a prompt (`f_a2`, `f_a3`, `f_g1`, `f_g2`,
  `f_g3`, `f_w2`, `f_canva4`), all rated `uncertain` by the detector (a palm over the mouth, an ambiguous
  sequence). The old rule was refusing those frames for the same crowd reasons; with the refusals gone, the
  detector gets to score every face-touching gesture, and it cannot tell most of them from a pill. This is the
  detector's own precision, not a fault of the new rule.
- Accuracy with an honest patient answering the prompts (only missed intakes count as errors): 67 % → **79 %**
  (26 of 33), real recordings 75 % → **90 %** (18 of 20). Accuracy counting any false prompt as an error: 61 % →
  52 % (`N`: 55 %).

**What would separate the new false prompts** (`results/M_ownership`, every event's evidence):

| Event | Holding grip seen (`delivery_evidence`) | Mouth open in the 1.5 s before the hand came |
|---|---|---|
| 13 real intakes | 8 yes, 5 no | the 5 without a grip: 0 to 29 % of the frames |
| 9 false prompts | 1 yes (the phone, which the object veto drops) | 23 to 82 %; 7 of the 8 at 35 % or more |

A pill-taker's mouth is closed until the hand arrives; the false prompts are people talking or with the mouth
already open. The rule "no holding grip seen and the mouth open at least 35 % of the time before the approach →
no event" would drop 6 of the 8 remaining false prompts (`f_a2`, `f_a3`, `f_g1`, `f_g2`, `f_w2`, `f_canva4`) and
no real intake on this set, leaving the cough (`f_canva1`) and `f_g3`. With it and the phone veto: any-alert
accuracy 73 %, honest-answer accuracy unchanged at 79 %. It is not implemented: the threshold was read off these
33 clips with a thin margin (29 % against 35 %), so it needs new footage before it can be trusted.

## Caveats

- **Identity is a stand-in.** The live system verifies the enrolled patient with OpenVINO face recognition (at most
  2 Hz). Here the largest face in each frame was treated as the verified patient, and a frame with 4+ faces failed
  identity, as `vision()` does. Real recognition can also drop out while a hand covers the face, so live results may
  be worse, not better.
- **Landmarks come from the server's ONNX port** of the MediaPipe graphs (the Reachy robot path,
  `services/landmarks/engine.py`). The browser runs MediaPipe WASM: the same models, but not byte-identical output.
- **The dataset is small**: 33 clips with one gesture each. `real/1_a2.mp4` was scored as a positive. It is assumed to
  be the missing `t_a2`, and its frames show a pill going to the mouth.
- Mode was `observe` (every event reported). In `dose` mode the first event becomes the candidate and pauses
  detection. Corpus logging was off (`INTAKE_V1_COLLECT=0`), as in the live container. The policy used the live
  defaults: mode `assisted`, auto-confirm at 0.75 or above, prompt at 0.30 or above.

## Files and how to rerun

- `harness/run_intake_eval.py`: the evaluation harness. It runs the system's own code from a read-only mount and
  adds only the identity stand-in and an observing wrapper on `apply_policy`. `--grace` enables the counterfactual.
- `harness/score.py`: computes the confusion counts.
- `harness/depth_analysis.py`: the depth readings of every clip's contact frames, under four normalisations, and
  how many clips each threshold would flag. `harness/depth_frame.py`: one frame with its depth map and sample
  points. `harness/objects_frame.py`: one frame with the detected objects and which hand holds what.
  `harness/ownership_frame.py`: one frame with every pose's nose, shoulders and wrists and every hand, to judge the
  hand-to-body rule by eye (`results/ownership_dump.txt` is the per-frame geometry of the four crowd clips).
- `harness/panels.py`: six panels of one frame, side by side: the landmarks, who owns the hand (green confirmed,
  yellow carried by memory), the depth map with the finger reading, the object detector, the intake detector's
  mouth zone and distances, and the decision with its three caps. The clip runs through the real monitor, so the
  stages and decisions are the live ones. Stills in `results/panels/*.jpg` (the phone call, a real auto-logged
  intake, a carried-ownership frame, the cough, a crowd intake); `results/panels/*.mp4` (not committed) are whole
  clips at 7.5 fps:

  ```bash
  MSYS_NO_PATHCONV=1 docker run --rm -e DEPTH_INPUT_SIZE=364 -v "C:/medcareai/MedAiCarePlus:/src:ro" \
    -v "C:/Users/Pearl/Downloads/pillintakeai:/data:ro" -v "C:/pilldetector:/work" -w /work/harness \
    --entrypoint python medcareai2-app -I -B /work/harness/panels.py --out /work/results/panels \
    still /data/real/f_w1.mp4 10.3 /data/real/t_g4.mp4 7.9      # or: video /data/real/t_w2.mp4 --every 2
  ```
- **Live, from the webcam** (3 Nov 2026): `harness/live_server.py` runs the same pipeline and rendering inside
  the app container (port 8765; the engine's own cadence for depth and objects, every 4th near-face frame, and
  panels 3 and 4 show the latest result with its age); `harness/live_camera.py` runs on the host with Anaconda's
  Python, grabs the webcam, posts each frame and shows the six panels (q quits, s saves a still, r resets the
  detector session). Measured on this laptop (4 Nov 2026): a single person at the webcam runs at 28 fps with the
  panels drawn on every second frame (26 fps with every frame), median inference 11 ms, median round trip 29 ms,
  with the depth and object models off; with them on, the frames that run them take about 250 ms, so the rate
  falls to about 10 fps while a hand is near the face. The clip `t_g4` fed through it as a camera was
  auto-logged, as offline. Getting there needed three fixes in the client: frames are posted from a thread while
  the camera keeps grabbing; the upload is one send of under 16 KB (480 × 270 JPEG, quality lowered when busy),
  because through Docker Desktop's port forwarding any request that needs more than one TCP window costs 44 ms
  (the `requests` library always does, and so does a 33 KB body); and the frame pacing tolerates the camera's
  jitter (a strict 1/30 s gate dropped every second frame).

  ```bash
  MSYS_NO_PATHCONV=1 docker run -d --name pill_live --no-healthcheck -p 8765:8765 -e DEPTH_INPUT_SIZE=266 \
    -v "C:/medcareai/MedAiCarePlus:/src:ro" -v "C:/pilldetector:/work" -w /work/harness \
    --entrypoint python medcareai2-app -I -B /work/harness/live_server.py     # once; `docker rm -f pill_live` to stop
  python harness/live_camera.py                       # the webcam; --source clip.mp4 plays a file as the camera
  ```
  Fast mode (how it runs now): add `-e DEPTH_EVERY=100000 -e OBJECT_EVERY=100000` to the server command, which
  leaves the depth and object models loaded but never run (panels 3 and 4 say "waiting"); `-e OBJECT_EVERY=6`
  runs the object detector less often instead. Identity is the harness stand-in (the largest face is the
  patient), not the OpenVINO recognition the real server uses.
- `results/<run>/summary.json`: per-clip verdicts, events, resets and ownership counters. Per-frame traces (with
  the depth and object readings in those runs) are in the per-clip JSON files of `run15`, `D_grace055`,
  `F_branch`, `G_depth364`, `H_depth_live`, `I_depth364_t08`, `J_objects_live`, `K_objects_drop` and
  `L_objects_tiny_drop`.
- The depth model is expected at `C:\medcareai\MedAiCarePlus\models\depth\depth_anything_v2_small.onnx` and the
  object detector at `C:\medcareai\MedAiCarePlus\models\objects\yolox_s.onnx` (copies are in
  `C:\pilldetector\models\`, ignored by git).

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "C:/medcareai/MedAiCarePlus:/src:ro" \
  -v "C:/Users/Pearl/Downloads/pillintakeai:/data:ro" -v "C:/pilldetector:/work" -w /work \
  --entrypoint python medcareai2-app -I -B /work/harness/run_intake_eval.py \
  --data /data --out /work/results/new_run --fps 15 --width 640 --workers 8
# with the depth model (add --depth-size 364 --depth-every 1 for a reading on every near-face frame):
#   ... --depth /src/models/depth/depth_anything_v2_small.onnx
# with the object detector (--object-veto drop for the no-event rule; --objects-every 1 for every near-face frame):
#   ... --objects /src/models/objects/yolox_s.onnx
python harness/score.py results/run15 results/new_run
python harness/depth_analysis.py results/I_depth364_t08
```
