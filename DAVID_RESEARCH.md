# Would Microsoft DAViD help the pill-intake detector?

Date: 17 November 2026. Question: would [DAViD](https://github.com/microsoft/DAViD) (ICCV 2025) raise the accuracy of
pill-intake detection, and could it tell whether the pill is really in the person's hand?

Method: DAViD's three Base models were run on 11 frames of the intake clips, next to the server's own landmarks and
its Depth Anything V2 depth reading (sections 3 and 4). The published evidence was gathered by four research tracks;
a skeptic re-checked each track against primary sources, and a final critic looked for gaps (sections 2 and 5).

## 1. The short answer

**No on both counts. DAViD would not raise intake accuracy, and it cannot tell whether a pill is in the hand.**

- **Depth: sharper, but it measures the same thing as before.** DAViD's depth is much crisper than Depth Anything
  V2 Small: each finger is a separate layer over the face. But the false alerts are hands that really touch the face,
  just as in a real intake. On the 9 frames with a hand at the mouth, intakes read 0.6 to 2.1 "face depths" in front
  of the face and non-intakes 0.2 to 2.2. The ranges overlap completely (section 4.1).
- **Matte: the pill counts as part of the person.** DAViD's soft foreground mask scored the pill as 100 % person in
  both open-palm frames, at every resolution, and drew the phone at the cheek as person too. So it cannot show a pill
  as a gap between the fingers (section 4.2).
- **Surface normals: one weak hint.** In one of the two open-palm frames the pill stands out as a bump on the palm.
  In the other it does not. A bump only says "something is on the palm" (section 4.2).
- **Whose hand it is: no help.** Microsoft's model card calls the mask "unsuitable for crowded scenes". In the probe
  it marked 24 of the 30 hands of the people standing behind the patient as person.
- **Cost: about 15 times the current depth model.** One DAViD Base model takes 1.8 s per frame on the server's 4 CPU
  threads, and all three take 5.5 s. Depth Anything V2 Small takes 0.12 s.
- **Its makers warn against this use.** Every DAViD model card says the outputs "should not be used as sole input
  for safety-critical applications (e.g., autonomous driving, medical use) without further validation".

**What could confirm the pill.** In four of the five probed real intakes the pill lies plainly in the open palm
about a second before the hand moves to the mouth. At the mouth the fingers hide it. Every deployed system that
verifies a dose makes the check cooperative: the patient shows the pill, takes it, drinks, then opens the mouth. The
robot already reminds the patient and listens for 「我吃完了」 ("I finished"), so a "show me the pill" step extends a flow
that exists (sections 5 and 6). One limit applies to any pill check: because pills are usually hidden by the hand,
"no pill seen" proves nothing, so a pill check can raise confidence but can never veto a gesture.

## 2. What DAViD is

From the paper ([arXiv 2507.15365](https://arxiv.org/html/2507.15365)), the repository and its four model cards.

- **Three outputs, per frame:** a soft human foreground mask, relative depth and surface normals. Base models use a
  ViT-B/16 (0.12 billion parameters, 172.4 billion multiply-adds per frame). Large models use a ViT-L/16 (0.34
  billion, 331.5 billion). One multi-task Large model gives all three outputs (389.9 billion).
- **Released as ONNX only.** There are no PyTorch weights and no training code
  ([issue #15](https://github.com/microsoft/DAViD/issues/15), [#19](https://github.com/microsoft/DAViD/issues/19)),
  so fine-tuning on pills would mean re-implementing the training. The input is fixed at 512×512, BGR, in [0, 1];
  inside, the ViT runs at 384×384 and a convolutional branch carries full-resolution detail to the decoder.
- **Trained only on synthetic people.** SynthHuman has 298,008 rendered images: 98,040 face close-ups, 99,992 upper
  bodies and 99,976 full bodies. The listed assets are body and face shape, pose, hair, clothing, glasses, headwear
  and worn accessories (rings, watches, gloves). No hand-held object is listed. Hands are posed independently of the
  face, and the papers do not describe staging contact between hand and face.
- **Depth is relative and covers the person only.** It is scale-and-shift invariant, and "we compute the depth loss
  on the foreground region only". So the depth of the background, or of anything held in the hand, was never
  trained.
- **Not built for video.** The maintainers confirm the outputs are per frame and that "the scale can vary from frame
  to frame" ([issue #9](https://github.com/microsoft/DAViD/issues/9), where a user reported flicker).
- **Accuracy.** On Goliath face close-ups, DAViD-Base depth error (RMSE) is 0.142, against 0.229 for Depth Anything
  V2 Large and 0.158 for Sapiens-2B. No result is reported for hands or fingers: the authors say the real ground truth
  is too coarse at the fingers and the mouth.
- **Speed.** The paper's only speeds are on an NVIDIA A100 (about 48 frames per second). No CPU figure is published;
  section 4.3 has the one measured here.
- **Stated limits.** These are extreme lighting, tattoos and printed patterns, and unusual scale. The mask is "unsuitable for
  crowded scenes or other objects". Licences: models and code MIT, dataset CDLA-Permissive-2.0.

## 3. What was tested

`harness/david_probe.py` runs inside the `medcareai2-app` image, so the face and hand landmarks come from the
server's own models and the depth reading is the server's own `front` (Depth Anything V2 Small, 266 px). For each
frame it first feeds the landmark engine the preceding second of video at 15 fps, as the eval harness does; given
one cold frame, the face model loses a face that a hand covers.

- **Frames.** 2 frames with the pill in an open palm before the approach (`t_a3` 1.21 s, `t_w1` 2.14 s). 5 intakes
  with the hand at the mouth (`t_g4` pinch; `t_a3`, `t_w1`, `t_g1`, `t_a1` palm to mouth). 4 not-taken gestures with
  the hand at or by the face (`f_canva1` cough, `f_w1` phone, `f_w2` laugh with a hand over the mouth, `f_g3` yawn).
  The contact frames are `AT_MOUTH` frames of run `V_final_check99`.
- **Models.** DAViD Base matte, depth and normals, CPU only, in `models/david/` (git-ignored, 449 MB each).
- **Three inputs per frame.** `full640` is the 640 px frame the harness uses. `crop640` is a square crop of it around
  the face and the hand, which adds no detail. `cropnat` is the same crop from the native 1920 px video, a best case
  that the robot cannot deliver (section 5.1).
- **Depth unit.** The hand's depth minus the face's median depth, divided by the face's own depth range (5th to 95th
  percentile over the visible face, about nose tip to cheek). Positive means nearer the camera than the face.
  Because DAViD's depth has an unknown scale and offset in every frame, only a within-frame ratio like this compares
  across frames.
- **Sign check.** DAViD's raw single-task depth output is larger for nearer surfaces. On all 11 frames the nose reads
  nearer than the face, the people behind read farther, and the raw depth rank-correlates with Depth Anything V2's
  disparity (nearer = larger) at +0.56 to +0.89 over the person's pixels. DAViD's demo negates this output
  (`is_inverse=True`) but not the multi-task model's. The probe uses the raw output.

## 4. Results

Numbers: `results/david_probe/probe.json`. One panel image per frame in `results/david_probe/`: the frame with hand
landmarks, DAViD's matte, depth and normals, and Depth Anything V2's disparity.

### 4.1 Hand at the mouth: does depth separate a pill from a cough?

| Frame | What happens | DA-V2 `front` | DAViD finger vs face | DAViD palm vs face |
|---|---|---|---|---|
| `t_g4` 7.62 s | intake: pinch at the lips | 0.41 | +2.10 | +2.13 |
| `t_a3` 2.40 s | intake: palm to mouth | 0.16 | +0.70 | +0.89 |
| `t_w1` 2.94 s | intake: palm to mouth | 0.15 | +0.63 | +0.81 |
| `t_g1` 1.95 s | intake: palm to mouth | 0.18 | +0.80 | +0.84 |
| `t_a1` 1.76 s | intake: palm to mouth | none (face covered) | +0.67 | +0.81 |
| `f_canva1` 2.00 s | not taken: cough behind the hand | 0.07 | +1.85 | +1.97 |
| `f_w1` 4.36 s | not taken: phone at the cheek | 0.22 | +2.07 | +2.21 |
| `f_w2` 2.02 s | not taken: laugh, hand over the mouth | none (face covered) | +0.17 | +0.76 |
| `f_g3` 3.27 s | not taken: yawn, hand beside the face | −0.38 | +1.99 | +2.08 |

DAViD values are from the native-resolution crop; the 640 px inputs give the same picture.

- **The ranges overlap completely.** The pinch intake (`t_g4`) reads like the cough, the phone and the yawn. The laugh
  (`f_w2`) reads like the palm-to-mouth intakes. Raising or lowering a threshold trades one kind of error for another.
- **The cause is physical, not the model.** A hand that tips a pill in, covers a cough or holds a phone lies on the
  face every time. A better depth model draws that layer more sharply, but it is still a hand on a face.
  `CHANGES_AND_IMPACT.md` section 4.2 reached the same conclusion for Depth Anything V2.
- **What DAViD does better.** Finger edges are crisp, and the people behind read far behind the patient (−17 to +0.2
  face depths; Depth Anything V2's `front` gives −0.8 to −0.1). The current reading already separates them, and the
  hand-to-person rule handles them without depth.

### 4.2 Pill in the open palm: can DAViD see it?

| Frame | Input | Pill size (px) | Matte on the pill | Pill depth vs palm | Pill surface tilt vs palm | Same tilt elsewhere on the hand |
|---|---|---|---|---|---|---|
| `t_a3` 1.21 s | full640 | 27×15 | 1.00 | −0.44 | 46° | 14–18° |
| | cropnat | 80×45 | 1.00 | −0.09 | 46° | 16–17° |
| `t_w1` 2.14 s | full640 | 23×13 | 1.00 | +0.13 | 28° | 27–37° |
| | cropnat | 67×39 | 1.00 | −0.26 | 34° | 24–41° |

- **The matte includes the pill.** It is 1.00 (person) over the whole pill box at every resolution. Held objects are
  part of the person to this model: the phone in `f_w1` is just as white (person) in its matte panel. The idea that a
  held object would show as a non-human hole is refuted on these frames.
- **Depth does not lift the pill off the palm.** The pill's depth relative to the palm swings from −0.44 to +0.13
  between inputs: noise, not a signal.
- **The normals see something in one frame.** In `t_a3` the pill tilts 46° from the palm, about three times any other
  patch of the hand, even at 27×15 px. In `t_w1` the cupped palm tilts 24–41° without a pill, so the pill does not
  stand out. A bump would also come from a coin, a crease or a fold of the hand.
- **The pills in these clips are oversized.** Using the face as a ruler (the face box spans the whole face mesh,
  about 14 cm cheek to cheek, and is 86–95 px wide in the 640 px frame), the stand-in pills are about 3.5 to 4.5 cm
  long: three to seven times a real 6 to 10 mm tablet. No pill-visibility result on these clips carries over to real
  tablets.

### 4.3 Cost

| Model (CPU, in the app container) | 4 threads (the server's setting) | 16 threads |
|---|---|---|
| DAViD Base matte | 1.82 s | 0.97 s |
| DAViD Base depth | 1.87 s | 0.94 s |
| DAViD Base normals | 1.76 s | 0.96 s |
| Depth Anything V2 Small, 266 px (current) | 0.12 s | – |

Each figure is the median of 5 runs on one 512×512 input. The live viewer's background models run on 1 to 2 threads,
where DAViD would be slower still; that was not measured. The laptop's RTX 5060 was not tried, because the server
container is CPU-only.

## 5. What would tell whether the pill is in the hand

### 5.1 How many pixels a real pill gets

The Reachy Mini camera is a Raspberry Pi Camera Module 3 Wide (Sony IMX708, 102° horizontal field of view;
[Pollen](https://huggingface.co/blog/pollen-robotics/reachy-mini-media-stack),
[Raspberry Pi](https://www.raspberrypi.com/documentation/accessories/camera.html)). The Wireless robot streams
1280×720. The server never sees that frame:

- with landmarks on the robot (the normal mode), the robot sends landmark points plus **two 640×480 snapshots a
  second**, used for identity (`medcare_reachy/bridge/runner.py`, `VISION_INTERVAL = 0.5`);
- with landmarks on the server, it sends a **480×360 JPEG** stream cut from the 960×720 centre of the frame.

At those sizes (focal length about 330 to 560 px, depending on the stream and on a sensor mode not yet confirmed on
the robot), a **6 mm tablet is about 4 to 7 px at 50 cm** and about 7 to 11 px held up at 30 cm. A 17 mm caplet held
up at 30 cm is about 19 to 32 px. In a pinch the fingers hide most of a small tablet; earlier medication-intake vision
work found pills "usually occluded" by the hand ([Batz et al., CRV 2005](https://stars.library.ucf.edu/scopus2000/4301)).
The tiny-object literature calls 2 to 8 px "very tiny"; a standard Faster R-CNN scores 0.0 AP there
([SimD, Table II](https://arxiv.org/html/2407.02394)). Full resolution exists in the camera (3840×2592, at most 10
fps on the Wireless), but the SDK fixes the stream format at start-up, and the research found no documented way to
grab one full-resolution still on demand.

### 5.2 What has been tried elsewhere

- **Off-the-shelf detectors have no pill.** COCO has no pill class, and LVIS has only "medicine" (34 training
  images). No published test of the open-vocabulary detectors (OWLv2, Grounding DINO, YOLO-World, YOLOE) on pills was
  found.
- **Hand-object contact models answer a different question.** 100DOH and Hands23 give one contact label per hand
  (none, self, other person, portable or fixed object). At the lips a pill hand would plausibly read "self contact",
  like a face touch, and both get worse on small objects; Hands23's grasp accuracy is 56 %
  ([100DOH](https://arxiv.org/pdf/2006.06669), [Hands23](https://par.nsf.gov/servlets/purl/10561847)).
- **Segment Anything prompted from fingertips segments the finger.** A point returns nested finger, hand or arm
  masks by design ([SAM](https://ar5iv.labs.arxiv.org/html/2304.02643)).
- **Pill datasets are close-up phone photos.** ePillID identifies pills at about 85 % MAP when only one side is seen
  ([arXiv 2005.14288](https://arxiv.org/abs/2005.14288)). CURE and VAIPE are top-down close-ups; VAIPE includes
  pills in a hand, but photographed up close.
- **The one passive "pill in hand, then into the mouth" system needs a camera on the wrist.** InHandPlus mounts the
  camera under the wrist, next to the pill: pill AP@0.5 0.83 and 92.7 % on 110 lab cases
  ([Sensors 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8196696/fullTextXML)).
- **Every deployed system is cooperative.** The CDC's video-observed TB therapy script: show each pill, put it in
  the mouth, drink, then open the mouth for inspection
  ([CDC eDOT toolkit](https://stacks.cdc.gov/view/cdc/46619/cdc_46619_DS1.pdf)). AiCure's patents guide the patient to
  hold the pill where the camera sees it and classify the open mouth as with or without a pill, but publish no
  accuracy ([US8605165B2](https://patents.google.com/patent/US8605165B2/en),
  [US11314964](https://patents.google.com/patent/US11314964)). In emocha's human-reviewed app, 97.9 % of 2,350 dose
  videos were accepted ([Holzman 2018](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5917780/fullTextXML)).
  No controlled study was found of how well an open-mouth check catches a pill hidden in the cheek.

### 5.3 Signals that are not the camera

- **A smart bottle or dispenser** records when it is opened, not what was swallowed, but a phone call or a yawn is
  never preceded by one. Electronic caps (MEMS) are the research reference for adherence
  ([El Alili et al., Br J Clin Pharmacol](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC4917812)).
- **A smartwatch** detected natural medication-taking gestures at 96.5 % true positives and 94.5 % true negatives, in
  a 28-person, mostly student sample ([Odhiambo et al., JMIR Human Factors](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=DOI:10.2196/42714)).
- **An ingestible sensor pill** is detected usually within 30 minutes, sometimes up to 2 hours, sometimes never
  ([FDA label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2020/207202s003lbl.pdf)).

### 5.4 The limit that applies to any pill check

Pills are usually hidden by the hand, so "no pill seen" carries no information and cannot veto a gesture. A pill
check can only raise confidence: it could turn a prompt into an auto-log. Today 5 of the 60 intakes auto-log (43 are
detected) and false auto-logs are zero, so a passive pill check would mostly mean fewer questions after real intakes, not fewer
false alerts. It removes false alerts only if the robot makes "show me the pill" a required step and downgrades
gestures without it. That is a design change, and the current 99 clips, which contain no such step, cannot measure
it.

## 6. Recommendation

**Do not add DAViD.** It changed nothing measurable on either question, costs about 15 times the current depth
model, flickers on video, and its makers caution against medical use as the only input.

**If the pill itself has to be confirmed, make it a step the robot leads, and record test footage before building
anything.** Every system that verifies a dose works this way. The robot already reminds the patient and listens for
「我吃完了」, so the step is: "please show me the pill" (held up about 30 cm from the head camera), the intake gesture
the detector already watches, a drink, then "please open your mouth". The footage needs real 6 to 10 mm tablets, shot
through the robot's own camera and stream, plus clips of drinking without a pill. The current clips' stand-in pills are
three to seven times too large, and no clip contains a show or open-mouth step, so nothing about pill visibility can be
measured on them today.

**A cheaper cue is already in the system and unused.** YOLOX reports a cup, bottle or wine glass at the mouth, and
`app/intake_v1/config.py` deliberately gives them no meaning, because "pills are taken with water". A cup or bottle
at the mouth within a few seconds after the hand-to-mouth contact is a positive cue that a phone call or a yawn does
not produce. It is untested: the clips contain no drinking without a pill, and on the robot path the server has only
the two snapshots a second unless the landmarks run on the server.

## 7. Limits

- 11 frames from 8 clips. This is a probe of what the models output, not an accuracy run. No verdict was rerun with
  DAViD in the loop, because no DAViD signal separated the classes on these frames.
- The pill boxes were marked by hand on the native frames.
- The depth unit (the face's own depth range) shrinks when a hand covers much of the face, so values on heavily
  covered frames are less certain. That does not change the overlap in 4.1.
- The pixel counts in 5.1 rest on the published camera optics and on a sensor mode that has not been confirmed on
  the robot. Counting the pixels of a bank card (85.6 mm) held at 50 cm in a snapshot would settle it.

## 8. Files

| Item | Location |
|---|---|
| Probe script | `harness/david_probe.py` (usage in its docstring) |
| Numbers and panels | `results/david_probe/probe.json`, `results/david_probe/*.jpg`, log `results/david_probe.log` |
| DAViD models (git-ignored) | `models/david/*.onnx`, downloaded from the URLs in the script's docstring |
