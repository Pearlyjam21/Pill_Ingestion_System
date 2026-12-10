"""Does the live server's hand-depth reading work in a busy room? Every real clip (each has people moving behind the
patient), every frame through the live pipeline; on frames where the patient's hand is at the mouth (stage
AT_MOUTH) three readings of that hand are compared:

  old    the live server before 9 Nov: the whole-frame map (266 px) of a frame LAG s earlier, sampled where the
         hand is now (the background thread's map was about that old when it was read)
  full   the whole-frame map of this same frame
  crop   the live server now: a DEPTH_SIDE px crop around the patient's face, this same frame's landmarks

There is no true depth to score against. With the hand at the mouth the fingers are at the lips or in front of them
(a hand holding a pill at the lips is in front of the chin), so `front` should be about 0 or above; well below 0
means the sample landed on something behind the patient (a wall, a person at the back), no reading means none at
all. The share above +0.3 is not an error: on 9 Nov the frames where the crop read much higher than the whole frame
showed a hand in front of the face that the 266 px whole-frame map had blurred into the face and chest.

  docker run --rm -v C:/medcareai/MedAiCarePlus:/src:ro -v C:/pilldetector:/work \
    -v C:/Users/Pearl/Downloads/pillintakeai:/data:ro -w /work/harness --entrypoint python medcareai2-app \
    -I -B depth_live_check.py /data/real/*.mp4
"""
import asyncio
import collections
import csv
import glob
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE_EVENT_DIR", "/tmp/live_events")
import live_server as ls  # noqa: E402

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from app.services import monitor_service as ms  # noqa: E402
from app.services.landmarks import depth as depth_mod  # noqa: E402
from app.services.landmarks import engine as eng  # noqa: E402
from app.services.landmarks.depth import DepthModel  # noqa: E402

LAG = 0.4          # seconds: the old live map's typical age when it was read
EVERY = 3          # read every 3rd at-the-mouth frame (each reading costs three depth runs)
BEHIND = -0.2      # front below this: the sample is behind the face, not on a finger at the lips


def patient_hand(entries, hands, owned, face):
    """The owned hand with a fingertip nearest the patient's mouth, and its entry."""
    points = face["points"]
    mouth = ((points[5][0] + points[8][0]) / 2 * ls.W, (points[2][1] + points[3][1]) / 2 * ls.H)
    best = None
    for index in owned["hand_indices"]:
        hand = hands[index]
        d = min((hand[t][0] * ls.W - mouth[0]) ** 2 + (hand[t][1] * ls.H - mouth[1]) ** 2 for t in depth_mod.TIPS)
        if best is None or d < best[0]:
            best = (d, index)
    return None if best is None else entries[best[1]]


async def run(clips, out_csv):
    ls.Background.submit = lambda self, *job: None          # the readings are made here, in step with the frames
    captured = {}
    process = eng.VisionEngine.process
    eng.VisionEngine.process = lambda self, *a: captured.__setitem__("packet", process(self, *a)) or captured["packet"]
    select = ms.select_owned_observations

    def selecting(*a, **k):
        out = select(*a, **k)
        if k.get("explain"):
            captured["owned"] = out[0]
        return out

    ms.select_owned_observations = selecting
    full_model = DepthModel("/work/models/depth/model.onnx", long_side=266, threads=4)
    crop_model = DepthModel("/work/models/depth/model.onnx", long_side=ls.DEPTH_SIDE, threads=4)
    live = ls.Live()
    rows = []
    for clip in clips:
        live.reset()
        capture = cv2.VideoCapture(clip)
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        recent = collections.deque(maxlen=int(round(LAG * fps)) + 1)
        seq, at_mouth = 0, 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (ls.W, ls.H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            recent.append(image)
            await live.step(image, seq / fps, want_grid=False)
            seq += 1
            packet, owned = captured["packet"], captured.get("owned")
            stage = (live.state.latest_detector or {}).get("stage")
            if stage != "AT_MOUTH" or not owned or not owned["hands"] or live.state.target_box is None:
                continue
            at_mouth += 1
            if at_mouth % EVERY:
                continue
            faces, hands = packet["faces"], packet["hands"]
            patient = next(i for i, f in enumerate(faces) if f["box"] is live.state.target_box)
            face = faces[patient]
            old = patient_hand(depth_mod.hand_depth(full_model.disparity(recent[0]), faces, hands), hands, owned, face)
            full = patient_hand(depth_mod.hand_depth(full_model.disparity(image), faces, hands), hands, owned, face)
            crop = patient_hand(ls.depth_reading(crop_model, image, faces, hands, patient, owned["hand_indices"])["entries"],
                                hands, owned, face)
            rows.append({"clip": os.path.basename(clip), "t": round(seq / fps, 2), "faces": len(faces), "hands": len(hands),
                         **{f"{name}_front": None if e is None else e["front"] for name, e in
                            (("old", old), ("full", full), ("crop", crop))}})
        print(f"{os.path.basename(clip)}: {seq} frames, {at_mouth} at the mouth", flush=True)
    with open(out_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(rows)} readings of the patient's hand at the mouth, {len({r['clip'] for r in rows})} clips "
          f"(mean {statistics.mean(r['faces'] for r in rows):.1f} faces, {statistics.mean(r['hands'] for r in rows):.1f} hands in view)")
    for name, label in (("old", f"old: whole frame, map {LAG:.1f} s old"), ("full", "whole frame, same frame"),
                        ("crop", f"crop {ls.DEPTH_SIDE} px, same frame")):
        values = [r[f"{name}_front"] for r in rows]
        read = [v for v in values if v is not None]
        behind = sum(v < BEHIND for v in read)
        near = sum(BEHIND <= v <= 0.3 for v in read)
        front = sum(v > 0.3 for v in read)
        print(f"  {label:<32} no reading {100 * (len(values) - len(read)) / len(values):5.1f} %   "
              f"behind the face (< {BEHIND}) {100 * behind / len(values):5.1f} %   "
              f"{BEHIND}..+0.3 {100 * near / len(values):5.1f} %   in front (> +0.3) {100 * front / len(values):5.1f} %   "
              f"median {statistics.median(read) if read else float('nan'):+.2f}")
    print(f"per-reading table: {out_csv}")


if __name__ == "__main__":
    clips = sorted(c for pattern in sys.argv[1:] for c in glob.glob(pattern))
    asyncio.run(run(clips, "/work/results/depth_live_check.csv"))
