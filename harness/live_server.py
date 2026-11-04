"""Live inference server: a camera frame in, the six-panel view out, as fast as the models allow.

Runs inside the medcareai2-app image (it has every model) and listens on port 8765. A client (live_camera.py on
the host, which can reach the webcam) POSTs JPEG frames with their capture time; the server runs the real
landmark engine, the hand-to-body rule with its memory, the intake detector and the policy, exactly as
run_intake_eval.py does (identity stand-in: the largest face is the verified patient), and returns the six panels
as one JPEG. The depth model and the object detector run on the engine's own cadence (every DEPTH_EVERY /
OBJECT_EVERY frames while a hand is near a face); panels 3 and 4 show their latest result with its age, so the
frame rate is the landmark engine's (about 30 ms a frame on this laptop), with a 200 ms hitch on the frames that
also run the two heavy models.

  docker run --rm -p 8765:8765 -v C:/medcareai/MedAiCarePlus:/src:ro -v C:/pilldetector:/work -w /work/harness \
    --entrypoint python medcareai2-app -I -B /work/harness/live_server.py
"""
import asyncio
import io
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INTAKE_V1_COLLECT", "0")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/src/models/depth/depth_anything_v2_small.onnx")
os.environ.setdefault("OBJECT_MODEL_PATH", "/src/models/objects/yolox_s.onnx")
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


class Background(threading.Thread):
    """Runs a model on the newest frame handed to it, over and over, in its own thread (ONNX Runtime releases the
    GIL, so this overlaps the frame loop). `result` is the latest output and `age()` how old it is; frames that
    arrive while it is busy are skipped, so it never falls behind."""

    def __init__(self, name, method, min_interval=0.4):
        super().__init__(daemon=True, name=name)
        self.method, self.min_interval = method, min_interval   # at most one run per min_interval: the models
        self.result, self.at = None, None                        # share the CPU with the landmark engine
        self._image, self._wake = None, threading.Event()
        self.start()

    def submit(self, image):
        self._image = image
        self._wake.set()

    def run(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            image = self._image
            if image is None:
                continue
            started = time.monotonic()
            try:
                result = self.method(image)
            except Exception as exc:        # a failed run must not kill the thread
                print(f"{self.name} failed: {exc}", flush=True)
                continue
            self.result, self.at = result, time.monotonic()
            time.sleep(max(0.0, self.min_interval - (time.monotonic() - started)))

    def age(self):
        return None if self.at is None else time.monotonic() - self.at


class Live:
    def __init__(self):
        self.service = LandmarkService.get_instance()
        if self.service.depth is None or self.service.objects is None:
            raise SystemExit(f"models unavailable: depth {self.service.depth_error}, objects {self.service.objects_error}")
        # Own instances on 2 threads each (the service's use 4): with the landmark engine's trackers on the same
        # CPU, 4 + 4 + 6 threads oversubscribed this laptop and the engine's 12 ms became 100 ms.
        from app.config import DEPTH_INPUT_SIZE, DEPTH_MODEL_PATH, OBJECT_MODEL_PATH, OBJECT_SCORE
        from app.services.landmarks.depth import DepthModel
        from app.services.landmarks.objects import ObjectDetector
        self.depth = Background("depth", DepthModel(DEPTH_MODEL_PATH, long_side=DEPTH_INPUT_SIZE, threads=2).disparity)
        self.objects = Background("objects", ObjectDetector(OBJECT_MODEL_PATH, threads=2, score=OBJECT_SCORE).detect)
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
        faces = packet["faces"]
        # The two heavy models run in the background on the newest frame; their latest result is read against
        # this frame's landmarks (at most a few hundred ms old), for the detector and the panels alike.
        if faces:
            self.depth.submit(image)          # the map is shown as soon as someone is in view
        if packet["hands"]:
            self.objects.submit(image)
        if self.depth.result is not None and faces and packet["hands"]:
            packet["hand_depth"] = depth_mod.hand_depth(self.depth.result, faces, packet["hands"])
        if self.objects.result is not None and packet["hands"]:
            packet["objects"] = self.objects.result
            packet["hand_objects"] = objects_mod.held_objects(self.objects.result, packet["hands"])
        now = time.monotonic()
        state = self.state
        if faces and len(faces) < 4:
            big = max(faces, key=lambda f: f["box"][2] * f["box"][3])
            state.target_box, state.identity_hits, state.verified_at, state.identity_status = big["box"], 2, now, "verified"
        else:
            state.target_box, state.identity_hits = None, 0
        owned, why = ms.select_owned_observations(faces, packet["poses"], packet["hands"], state.target_box,
                                                  memory=state.ownership, timestamp=1000.0 + rel_t, explain=True)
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
        depth_note = "(no map yet)" if self.depth.result is None else f"(map {self.depth.age():.1f} s old)"
        objects_note = "(no detection yet)" if self.objects.result is None else f"({self.objects.age():.1f} s old)"
        grid_panels = [
            panels.panel_landmarks(frame, packet),
            panels.panel_ownership(frame, packet, owned, why, state),
            panels.panel_depth(frame, packet, owned, self.service, disparity=self.depth.result, note=depth_note)
            if self.depth.result is not None else _waiting(frame, "3  Depth: waiting for the first map (needs a face in view)"),
            panels.panel_objects(frame, packet, owned, self.service, found=self.objects.result or [], note=objects_note),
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
