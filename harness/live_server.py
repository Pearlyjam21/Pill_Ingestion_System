"""Live inference server: a camera frame in, the six-panel view out, as fast as the models allow.

Runs inside the medcareai2-app image and listens on port 8765; the depth and object models are read from
/work/models (C:\\pilldetector\\models), since the server repo now holds them out. A client (live_camera.py on
the host, which can reach the webcam) POSTs JPEG frames with their capture time; the server runs the real
landmark engine, the hand-to-body rule with its memory, the intake detector and the policy, exactly as
run_intake_eval.py does (identity stand-in: the largest face is the verified patient), and returns the six panels
as one JPEG.

Four things keep it fast in a crowd. Each tracker's landmark runs for the faces / hands / bodies it follows go
out together instead of one after another (the same landmarks, one run's wait instead of one per person). The
people at the back are not followed (Focus: faces much smaller than the patient's, hands and bodies out of the
patient's reach; LIVE_FOCUS=0 follows everyone). The depth model and the object detector run in background threads, only while the patient's hand is near the
patient's face (depth also every IDLE_EVERY s with just a face in view, for panel 3). And depth sees a square crop
around the patient's face, not the whole frame: the face and hand get three times the pixels for less work, and
the people and clutter behind are left out. Each background result is read with the landmarks of the frame it
was made from and handed once to the next frame's matching hand (one reading per run, as on the server), never
an old map sampled where the hand is now.

  docker run --rm -p 8765:8765 -v C:/medcareai/MedAiCarePlus:/src:ro -v C:/pilldetector:/work -w /work/harness \
    --entrypoint python medcareai2-app -I -B /work/harness/live_server.py
"""
import asyncio
import io
import math
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import partial

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INTAKE_V1_COLLECT", "0")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/work/models/depth/model.onnx")
os.environ.setdefault("OBJECT_MODEL_PATH", "/work/models/objects/yolox_s.onnx")
# The engine's own depth / object cadence is off here: this server runs both models in background threads
# (Background, below) and attaches their latest result to the current frame, so the frame loop never waits for
# them. 100000 means "never" while the models stay loaded.
os.environ["DEPTH_EVERY"] = "100000"
os.environ["OBJECT_EVERY"] = "100000"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request, Response  # noqa: E402
from PIL import Image  # noqa: E402

import panels  # noqa: E402
from app.services import monitor_service as ms  # noqa: E402
from app.services.landmarks import depth as depth_mod  # noqa: E402
from app.services.landmarks import objects as objects_mod  # noqa: E402
from app.services.intake_detection import PillIngestionDetector  # noqa: E402
from app.services.landmark_service import LandmarkService  # noqa: E402

W, H = panels.W, panels.H
RANK = {"none": 0, "uncertain": 1, "confirmed": 2}
# The temporal pipeline latches in COOLDOWN after it emits a candidate (one physical dose attempt per detector
# session); the real server starts a fresh detector session when the candidate is used or expires unread. This
# viewer has no candidate flow, so it re-arms itself this long after an event, to keep showing what the next
# gesture would do. Viewer only: the server's behaviour is unchanged.
REARM_SECONDS = 2.0
EVENT_DIR = os.environ.get("LIVE_EVENT_DIR", "/work/results/panels/live_events")
DEPTH_SIDE = int(os.environ.get("LIVE_DEPTH_SIDE", "196"))   # the depth crop's input side, a multiple of 14
CROP_FACES = 2.6        # the depth crop's side in face sizes: the face, a hand at the mouth, and room around them
NEAR_EVERY = 0.3        # seconds between depth / object runs while the patient's hand is near the face
IDLE_EVERY = 2.0        # seconds between depth runs with only a face in view (panel 3 stays current)
# People at the back (Focus): faces smaller than FACE_KEEP of the patient's are not followed, nor hands and bodies
# farther than REACH_ZONE of the patient's shoulder widths from the patient's shoulders. LIVE_FOCUS=0 follows all.
FOCUS = os.environ.get("LIVE_FOCUS", "1") != "0"
FACE_KEEP = 0.7
REACH_ZONE = 3.5


class Background(threading.Thread):
    """Runs a model job in its own thread (ONNX Runtime releases the GIL, so this overlaps the frame loop). The frame
    loop hands it a job only when `due`: idle, and the last run started at least `interval` ago. `result` is the
    latest output and `age()` how old it is; `take()` returns a new result once, to the first frame after it."""

    def __init__(self, name, method):
        super().__init__(daemon=True, name=name)
        self.method = method
        self.result, self.at, self.started = None, None, -math.inf
        self._job, self._busy, self._fresh = None, False, False
        self._wake = threading.Event()
        self.start()

    def due(self, interval):
        return not self._busy and time.monotonic() - self.started >= interval

    def submit(self, *job):
        self._busy, self._job, self.started = True, job, time.monotonic()
        self._wake.set()

    def take(self):
        if not self._fresh:
            return None
        self._fresh = False
        return self.result

    def run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            try:
                result = self.method(*self._job)
            except Exception as exc:        # a failed run must not kill the thread
                print(f"{self.name} failed: {exc}", flush=True)
            else:
                self.result, self.at, self._fresh = result, time.monotonic(), True
            finally:
                self._busy = False

    def age(self):
        return None if self.at is None else time.monotonic() - self.at


class Focus:
    """Where the patient was on the last frame, so the trackers can skip the people at the back. Only the patient's
    face is used (size survey 9 Nov, 33 clips: other faces are a median 0.49 of the patient's, 96 % below 0.7), so
    faces below FACE_KEEP of it are not followed. Only a hand within reach of the patient's wrist can be the
    patient's, and only a body near such a hand can be its rival, so hands and bodies whose box lies farther than
    REACH_ZONE shoulder widths from the patient's shoulders are not followed either. (Hand size does not tell the
    patient's hands from others', and a body within reach must stay: it is the rival that keeps its hands from
    being counted as the patient's.) Unknown (no patient face, or no body matched to it) skips nothing."""

    def __init__(self):
        self.face = self.centre = self.reach = None

    def update(self, face_roi, owned, poses):
        self.face = None if face_roi is None else max(face_roi.width, face_roi.height)
        self.centre = self.reach = None
        if owned is not None and owned.get("shoulders") is not None and owned.get("pose_index") is not None:
            (ax, ay), (bx, by) = poses[owned["pose_index"]]["shoulders"]
            self.centre = (owned["shoulders"][0] * W, owned["shoulders"][1] * H)
            self.reach = REACH_ZONE * math.hypot((ax - bx) * W, (ay - by) * H)

    def keep(self, name, roi):
        if not FOCUS:
            return True
        if name == "face":
            return self.face is None or max(roi.width, roi.height) >= FACE_KEEP * self.face
        if self.centre is None:
            return True
        x0, y0, x1, y1 = roi.bounds()
        dx = max(x0 - self.centre[0], 0.0, self.centre[0] - x1)
        dy = max(y0 - self.centre[1], 0.0, self.centre[1] - y1)
        return math.hypot(dx, dy) <= self.reach


def parallel_trackers(engine, pool, focus):
    """Each tracker runs its landmark model once per face / hand / body it follows, one after another. Here the runs
    for the ones it already follows go out to `pool` together, so a crowd costs about one run's wait, not one per
    person, and the ones `focus` says are at the back are not followed at all (neither kept nor newly detected).
    The same model on the same crops gives the same landmarks; the engine's own step still decides everything else
    (when to detect, presence, merging two crops that found the same person)."""
    for name, tracker in engine.trackers.items():
        keep = partial(focus.keep, name)
        tracker.detect = partial(_kept, tracker.detect, keep)
        tracker.step = partial(_parallel_step, tracker, tracker.step, tracker.landmarks, pool, keep)


def _kept(detect, keep, image):
    return [roi for roi in detect(image) if keep(roi)]


def _parallel_step(tracker, step, landmarks, pool, keep, image):
    if tracker.frames % tracker.run_every == 0:
        tracker.rois = [roi for roi in tracker.rois if keep(roi)]
    rois = list(tracker.rois)
    if tracker.frames % tracker.run_every or not rois:
        return step(image)
    # All of them, the first too: they run while step() runs the detector, when one is due this frame.
    pending = {id(roi): pool.submit(landmarks, image, roi) for roi in rois}
    tracker.landmarks = lambda image_, roi: (pending.pop(id(roi)).result() if id(roi) in pending
                                             else landmarks(image_, roi))
    try:
        return step(image)
    finally:
        del tracker.landmarks


def crop_box(box):
    """The square the depth model sees, in frame pixels, around a face box (normalised x, y, w, h): CROP_FACES face
    sizes wide, centred a quarter face below the face's centre (where a hand at the mouth is), inside the frame."""
    x, y, w, h = box
    side = min(H, max(4 * depth_mod.PATCH, CROP_FACES * max(w * W, h * H)))
    cx, cy = (x + w / 2) * W, (y + 0.75 * h) * H
    x0, y0 = min(max(0.0, cx - side / 2), W - side), min(max(0.0, cy - side / 2), H - side)
    return int(x0), int(y0), int(x0 + side), int(y0 + side)


def _to_crop(points, box):
    x0, y0, x1, y1 = box
    return [[(p[0] * W - x0) / (x1 - x0), (p[1] * H - y0) / (y1 - y0)] + list(p[2:]) for p in points]


def depth_reading(model, image, faces, hands, face, mine):
    """Background job: the depth map of the crop around faces[face], and each hand's reading (depth.hand_depth)
    from this same frame's landmarks, moved into the crop's coordinates."""
    box = crop_box(faces[face]["box"])
    disparity = model.disparity(image.crop(box))
    x0, y0, x1, y1 = box
    crop_faces = [{**f, "box": [(f["box"][0] * W - x0) / (x1 - x0), (f["box"][1] * H - y0) / (y1 - y0),
                                f["box"][2] * W / (x1 - x0), f["box"][3] * H / (y1 - y0)],
                   "points": _to_crop(f["points"], box)} for f in faces]
    entries = depth_mod.hand_depth(disparity, crop_faces, [_to_crop(hand, box) for hand in hands])
    return {"map": disparity, "box": box, "faces": faces, "hands": hands, "entries": entries, "mine": mine}


def object_reading(detector, image, hands):
    """Background job: the objects in the frame and what each of this frame's hands holds."""
    found = detector.detect(image)
    return {"found": found, "hands": hands, "entries": objects_mod.held_objects(found, hands)}


def in_step(result, hands):
    """A background result, made on an earlier frame, for this frame's hands: each hand takes the entry of the
    earlier hand whose wrist was nearest, if it moved less than that hand's own size since; else None."""
    out = []
    for hand in hands:
        best = None
        for old, entry in zip(result["hands"], result["entries"]):
            moved = math.hypot((hand[0][0] - old[0][0]) * W, (hand[0][1] - old[0][1]) * H)
            size = max((max(p[0] for p in old) - min(p[0] for p in old)) * W,
                       (max(p[1] for p in old) - min(p[1] for p in old)) * H)
            if moved <= size and (best is None or moved < best[0]):
                best = (moved, entry)
        out.append(None if best is None else best[1])
    return out


class Live:
    def __init__(self):
        self.service = LandmarkService.get_instance()
        if self.service.depth is None or self.service.objects is None:
            raise SystemExit(f"models unavailable: depth {self.service.depth_error}, objects {self.service.objects_error}")
        # The landmark models again on LIVE_MODEL_THREADS ONNX Runtime threads each, 1 by default (the service, which
        # has just checked these files, loads them on 2): each person's run already goes out in parallel
        # (parallel_trackers), so in a crowd a second thread inside a run mostly spin-waits. 9 Nov, 1 vs 2 threads:
        # crowd t_g4 14.6 vs 14.8 fps at 288 vs 470 ms of CPU a frame; one face t_canva1 15.8 vs 17.7 fps at 290 vs
        # 426 ms. LIVE_MODEL_THREADS=2 buys back that 11 % with one person for a half more CPU.
        from app.config import LANDMARK_MODEL_DIR
        from app.services.landmarks.engine import load_models
        self.service.models = load_models(LANDMARK_MODEL_DIR, threads=int(os.environ.get("LIVE_MODEL_THREADS", "1")))
        # Own instances on 2 threads each (the service's use 4): with the landmark engine's trackers on the same
        # CPU, 4 + 4 + 6 threads oversubscribed this laptop and the engine's 12 ms became 100 ms.
        from app.config import DEPTH_MODEL_PATH, OBJECT_MODEL_PATH, OBJECT_SCORE
        from app.services.landmarks.depth import DepthModel
        from app.services.landmarks.objects import ObjectDetector
        self.depth = Background("depth", partial(depth_reading, DepthModel(DEPTH_MODEL_PATH, long_side=DEPTH_SIDE, threads=2)))
        self.objects = Background("objects", partial(object_reading, ObjectDetector(OBJECT_MODEL_PATH, threads=2,
                                                                                    score=OBJECT_SCORE)))
        self.pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="instances")   # parallel_trackers
        self.detector = PillIngestionDetector()
        self.lock = asyncio.Lock()      # frames go through one at a time, in order
        self.latest = {"event": None, "verdict": "none"}
        real_apply = ms.apply_policy

        def observing(result, **kw):
            out = real_apply(result, **kw)
            if result.get("decision") in ("confirmed", "uncertain"):
                self.latest["event"] = (result, out)
                if RANK[out["decision"]] > RANK[self.latest["verdict"]]:
                    self.latest["verdict"] = out["decision"]
            return out

        ms.apply_policy = observing
        self.reset()

    def reset(self):
        self.engine = self.service.new_engine()
        self.focus = Focus()
        parallel_trackers(self.engine, self.pool, self.focus)
        self.registry = ms.MonitorRegistry()
        self.state = ms.MonitorSession(session_id=str(uuid.uuid4()), generation=str(uuid.uuid4()), u_id=1,
                                       intk_id=None, face_label="patient", display_name="patient", mode="observe",
                                       client_type="browser")
        self.latest = {"event": None, "verdict": "none"}
        self.seq = 0
        self.t0 = None
        self.events = 0
        self.cooldown_since = None
        self.saved_event = None
        self.contact_saved = False

    async def step(self, image, capture_time: float, want_grid: bool = True):
        """One frame through the pipeline; returns the six-panel grid (BGR) and the frame's timing."""
        started = time.monotonic()
        if self.t0 is None:
            self.t0 = capture_time
        rel_t = capture_time - self.t0
        self.seq += 1
        packet = self.engine.process(image, self.seq, (1000.0 + rel_t) * 1000.0)
        faces, hands = packet["faces"], packet["hands"]
        # A background result that came back since the last frame goes to this frame's hands, once: one reading
        # per run, as on the server, where a run belongs to the frame it was made from.
        depth, found = self.depth.take(), self.objects.take()
        if depth is not None and hands:
            packet["hand_depth"] = in_step(depth, hands)
        if found is not None and hands:
            packet["objects"] = found["found"]
            packet["hand_objects"] = in_step(found, hands)
        now = time.monotonic()
        state = self.state
        patient = None
        if faces and len(faces) < 4:
            patient = max(range(len(faces)), key=lambda i: faces[i]["box"][2] * faces[i]["box"][3])
            state.target_box, state.identity_hits, state.verified_at, state.identity_status = faces[patient]["box"], 2, now, "verified"
        else:
            state.target_box, state.identity_hits = None, 0
        owned, why = ms.select_owned_observations(faces, packet["poses"], hands, state.target_box,
                                                  memory=state.ownership, timestamp=1000.0 + rel_t, explain=True)
        face_rois = self.engine.trackers["face"].rois          # in step with faces (the tracker's found order)
        self.focus.update(face_rois[patient] if patient is not None and patient < len(face_rois) else None,
                          owned, packet["poses"])
        # The two heavy models run on this frame, in the background, while the patient's own hand is near the
        # patient's face (where the detector uses them); depth also now and then with only a face, for panel 3.
        near = bool(patient is not None and owned and owned["hands"]
                    and depth_mod.near_face([faces[patient]], owned["hands"]))
        if patient is not None and self.depth.due(NEAR_EVERY if near else IDLE_EVERY):
            self.depth.submit(image, faces, hands, patient, owned["hand_indices"] if owned else [])
        if near and self.objects.due(NEAR_EVERY):
            self.objects.submit(image, hands)
        pub = await self.registry.landmarks(state, packet)
        det = pub.get("detector") or {}
        if det.get("stage") == "COOLDOWN":
            if self.cooldown_since is None:
                self.cooldown_since = rel_t
                self.events += 1
            elif rel_t - self.cooldown_since >= REARM_SECONDS:
                await ms._new_detector_session(state)       # the next gesture is scored afresh
                self.cooldown_since = None
        else:
            self.cooldown_since = None
        inference = time.monotonic() - started
        self._log_hand_near_mouth(owned, det, rel_t)
        if not want_grid:
            return None, inference, rel_t
        frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        objects_note = ("(runs with a hand at the face)" if self.objects.result is None
                        else f"({self.objects.age():.1f} s old)")
        grid_panels = [
            panels.panel_landmarks(frame, packet),
            panels.panel_ownership(frame, packet, owned, why, state),
            panel_depth_crop(frame, self.depth.result, self.depth.age(), near)
            if self.depth.result is not None else _waiting(frame, "3  Depth: waiting for the first map (needs a face in view)"),
            panels.panel_objects(frame, packet, owned, self.service,
                                 found=self.objects.result["found"] if self.objects.result else [], note=objects_note),
            panels.panel_detector(frame, packet, owned, det, self.detector),
            panels.panel_decision(det, self.latest["event"], state, rel_t, self.latest["verdict"],
                                  f"live, inference {inference * 1000:.0f} ms",
                                  extra_rows=[f"events so far: {self.events} (the viewer re-arms {REARM_SECONDS:.0f} s "
                                              f"after each one)"]),
        ]
        grid = np.vstack([np.hstack(grid_panels[:3]), np.hstack(grid_panels[3:])])
        if det.get("stage") == "AT_MOUTH" and not self.contact_saved:
            # The first contact frame of each event: how the hand looked at the mouth.
            self.contact_saved = True
            os.makedirs(EVENT_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(EVENT_DIR, f"contact_{time.strftime('%H%M%S')}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        elif det.get("stage") in ("READY", "CALIBRATING"):
            self.contact_saved = False
        event = self.latest["event"]
        if event is not None and event is not self.saved_event:
            # One frame per event, with its evidence, so a live session can be looked at afterwards.
            self.saved_event = event
            result, policy = event
            os.makedirs(EVENT_DIR, exist_ok=True)
            path = os.path.join(EVENT_DIR, f"event_{time.strftime('%H%M%S')}_{result.get('decision')}.jpg")
            cv2.imwrite(path, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"event at t={rel_t:.2f}s: detector {result.get('decision')} {result.get('event_confidence')} "
                  f"({result.get('decision_reason')}; style {result.get('event_style')}; {result.get('completion_reason')}; "
                  f"grip seen {result.get('delivery_evidence')}; contradiction {result.get('safety_contradiction')}; "
                  f"flat palm {result.get('flat_palm_ratio')}; mouth open before/during/after "
                  f"{result.get('mouth_open_before')}/{result.get('mouth_open_during')}/{result.get('mouth_open_after')}) "
                  f"-> policy {policy.get('decision')} ({policy.get('decision_reason')}); why not 0.82: "
                  f"{panels.why_not_confirmed(result) or 'met'}; saved {path}", flush=True)
        return grid, inference, rel_t


    def _log_hand_near_mouth(self, owned, det, rel_t):
        """One line per frame with the patient's hand within 1.5 mouth widths of the mouth: the grip the detector
        sees and the numbers behind it, so a live gesture can be read afterwards (docker logs pill_live)."""
        if not owned or not owned["hands"]:
            return
        from app.services.landmarks.packets import FACE_INDICES, HAND_INDICES
        from app.services.intake_detection import euclidean, FINGER_EXTENDED_THRESH, PINCH_RATIO_THRESH
        mouth = self.detector.compute_mouth_geometry(ms.full_points(owned["face"], FACE_INDICES), W, H)
        for hand in owned["hands"]:
            f = self.detector.compute_hand_features(ms.full_points(hand, HAND_INDICES), mouth, W, H)
            if f["fingertip_to_mouth_norm"] > 1.5:
                continue
            index_pip = (hand[3][0] * W, hand[3][1] * H)        # compact index 3 = hand landmark 6
            index_ratio = euclidean(f["index_tip"], f["palm_center"]) / max(1e-6, euclidean(index_pip, f["palm_center"]))
            grip = "pinch" if f["pinch"] else "loose grip" if f["loose_grip"] else "flat palm" if f["flat_palm"] else "fist" if f["fist"] else "open"
            print(f"hand t={rel_t:.2f}s stage {det.get('stage')} tip->mouth {f['fingertip_to_mouth_norm']:.2f} grip {grip}: "
                  f"thumb-index {euclidean(f['thumb_tip'], f['index_tip']) / f['palm_size']:.2f} of palm (pinch needs < {PINCH_RATIO_THRESH}), "
                  f"index tip/knuckle {index_ratio:.2f} (extended needs > {FINGER_EXTENDED_THRESH}), fingers extended {f['extended_count']}, "
                  f"covered {f['mouth_occlusion_score']:.2f}, knuckle in mouth box {f['palm_center_in_mouth_roi']}", flush=True)


def _waiting(frame, text):
    canvas = (frame * 0.3).astype(np.uint8)
    panels.title(canvas, text)
    return canvas


def panel_depth_crop(frame, result, age, near):
    """Panel 3: the latest depth map on the crop it was made from, each hand's reading where it was taken."""
    canvas = (frame * 0.35).astype(np.uint8)
    x0, y0, x1, y1 = result["box"]
    disparity = result["map"]
    normalised = ((disparity - disparity.min()) / max(1e-6, float(np.ptp(disparity))) * 255).astype(np.uint8)
    canvas[y0:y1, x0:x1] = cv2.resize(cv2.applyColorMap(normalised, cv2.COLORMAP_INFERNO), (x1 - x0, y1 - y0))
    cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), panels.WHITE, 1)
    rows = []
    for index, (hand, entry) in enumerate(zip(result["hands"], result["entries"])):
        mine = index in result["mine"]
        if entry is None:
            if mine:
                rows.append("patient's hand: no reading (face too small or covered)")
            continue
        points = result["faces"][entry["face"]]["points"]
        mouth = ((points[5][0] + points[8][0]) / 2 * W, (points[2][1] + points[3][1]) / 2 * H)
        tip = min(depth_mod.TIPS, key=lambda t: (hand[t][0] * W - mouth[0]) ** 2 + (hand[t][1] * H - mouth[1]) ** 2)
        at = panels.px((hand[tip][0] + depth_mod.TIP_INSET * (hand[0][0] - hand[tip][0]),
                        hand[tip][1] + depth_mod.TIP_INSET * (hand[0][1] - hand[tip][1])))
        colour = panels.GREEN if mine else panels.GREY
        cv2.circle(canvas, at, 5, colour, 2)
        cv2.putText(canvas, f"{entry['front']:+.2f}", (at[0] + 8, at[1] - 8), panels.FONT, 0.5, colour, 1, cv2.LINE_AA)
        if mine:
            rows.append(f"patient's hand: front {entry['front']:+.2f}  (0 = at the face, + = in front)")
    if not near:
        rows.append(f"no hand at the face: map every {IDLE_EVERY:.0f} s")
    rows = rows or ["no hand on the map"]
    panels.lines(canvas, rows, origin=(8, H - 20 * len(rows)), colour=panels.WHITE)
    panels.title(canvas, f"3  Depth, {DEPTH_SIDE} px crop on the patient's face: bright = near (map {age:.1f} s old)")
    return canvas


app = FastAPI()
live = None


@app.on_event("startup")
def start():
    global live
    live = Live()
    print("live inference ready", flush=True)


@app.get("/health")
def health():
    return {"ready": live is not None, "frames": live.seq if live else 0}


@app.post("/echo")
async def echo(request: Request):
    """Transport benchmark: how long a body of this size takes to arrive."""
    data = await request.body()
    return {"bytes": len(data)}


@app.post("/reset")
async def reset():
    async with live.lock:
        live.reset()
    return {"ok": True}


@app.post("/frame")
async def frame(request: Request):
    """Body: a JPEG. Query: t = capture time (seconds, the client's clock), grid=0 to skip rendering."""
    t0 = time.monotonic()
    data = await request.body()
    image = Image.open(io.BytesIO(data)).convert("RGB")
    if image.size != (W, H):
        image = image.resize((W, H), Image.Resampling.BILINEAR)
    t1 = time.monotonic()
    capture_time = float(request.query_params.get("t", time.time()))
    want_grid = request.query_params.get("grid", "1") != "0"
    async with live.lock:
        t2 = time.monotonic()
        grid, inference, rel_t = await live.step(image, capture_time, want_grid)
        t3 = time.monotonic()
    headers = {"X-Inference-Ms": f"{inference * 1000:.0f}", "X-Rel-T": f"{rel_t:.3f}",
               "X-Stage": str((live.state.latest_detector or {}).get("stage")),
               "X-Verdict": live.latest["verdict"]}
    if grid is None:
        encoded = None
    else:
        ok, encoded = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    t4 = time.monotonic()
    TIMING.append((t1 - t0, t2 - t1, inference, (t3 - t2) - inference, t4 - t3))
    if len(TIMING) % 60 == 0:
        last = TIMING[-60:]
        mean = [1000 * sum(row[i] for row in last) / len(last) for i in range(5)]
        print(f"server timing, mean of 60: decode {mean[0]:.0f} ms, waiting for the lock {mean[1]:.0f} ms, inference "
              f"{mean[2]:.0f} ms, render {mean[3]:.0f} ms, encode {mean[4]:.0f} ms", flush=True)
    if encoded is None:
        return Response(status_code=204, headers=headers)
    return Response(content=encoded.tobytes(), media_type="image/jpeg", headers=headers)


TIMING = []


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("LIVE_PORT", "8765")), log_level="warning")
