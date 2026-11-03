"""Six panels, one frame: what each part of the pill-intake system sees, side by side.

  1 Landmarks (MediaPipe as ONNX)  2 Who owns the hand (the rule + memory)  3 Depth (Depth Anything V2)
  4 Objects (YOLOX-S, COCO)        5 Intake detector (mouth zone, distances)  6 Decision (detector, policy, flags)

The clip runs through the real monitor exactly as harness/run_intake_eval.py does (identity stand-in: the largest
face is the verified patient), so panels 2, 5 and 6 show the live state at that moment; panels 3 and 4 run the
depth and object models on the rendered frame directly, so they are filled even on frames the engine skips.

Usage (inside the medcareai2-app image, /src = MedAiCarePlus, /data = the clips, /work = C:\\pilldetector):
  python -I -B panels.py --out /work/results/panels still /data/real/f_w1.mp4 10.2 /data/real/t_g4.mp4 7.6
  python -I -B panels.py --out /work/results/panels video /data/real/t_w2.mp4 --every 2
"""
import argparse
import asyncio
import os
import sys
import uuid

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("INTAKE_V1_COLLECT", "0")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/src/models/depth/depth_anything_v2_small.onnx")
os.environ.setdefault("OBJECT_MODEL_PATH", "/src/models/objects/yolox_s.onnx")

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app.routers.api_monitor import LandmarkPayload  # noqa: E402
from app.services import monitor_service as ms  # noqa: E402
from app.services.intake_detection import PillIngestionDetector  # noqa: E402
from app.services.landmark_service import LandmarkService  # noqa: E402
from app.services.landmarks import depth as depth_mod  # noqa: E402
from app.services.landmarks import objects as objects_mod  # noqa: E402
from app.services.landmarks.packets import FACE_INDICES, HAND_INDICES  # noqa: E402

W, H = 640, 360
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREEN, YELLOW, RED, GREY, CYAN, ORANGE = ((255, 255, 255), (0, 220, 0), (0, 220, 255), (0, 0, 255),
                                                 (150, 150, 150), (255, 220, 0), (0, 140, 255))
POSE_COLOURS = [(0, 200, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (128, 128, 255)]


def px(point):
    return int(point[0] * W), int(point[1] * H)


def title(canvas, text):
    cv2.rectangle(canvas, (0, 0), (W, 22), (0, 0, 0), -1)
    cv2.putText(canvas, text, (6, 16), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def lines(canvas, rows, origin=(8, 44), colour=WHITE, scale=0.46, step=20):
    x, y = origin
    for row in rows:
        cv2.putText(canvas, row, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)
        y += step


def draw_hand(canvas, hand, colour, label=None):
    for point in hand:
        cv2.circle(canvas, px(point), 2, colour, -1)
    cv2.circle(canvas, px(hand[0]), 6, colour, 2)
    if label:
        cv2.putText(canvas, label, (px(hand[0])[0] + 8, px(hand[0])[1] + 5), FONT, 0.45, colour, 1, cv2.LINE_AA)


def panel_landmarks(frame, packet):
    canvas = frame.copy()
    for face in packet["faces"]:
        x, y, w, h = face["box"]
        cv2.rectangle(canvas, px((x, y)), px((x + w, y + h)), WHITE, 1)
        for point in face["points"]:
            cv2.circle(canvas, px(point), 2, WHITE, -1)
    for index, pose in enumerate(packet["poses"]):
        colour = POSE_COLOURS[index % len(POSE_COLOURS)]
        cv2.circle(canvas, px(pose["nose"]), 5, colour, -1)
        cv2.putText(canvas, f"P{index}", (px(pose['nose'])[0] + 6, px(pose['nose'])[1] - 6), FONT, 0.45, colour, 1, cv2.LINE_AA)
        shoulders = [px(p) for p in pose["shoulders"]]
        cv2.line(canvas, shoulders[0], shoulders[1], colour, 2)
        for wrist in pose["wrists"]:
            cv2.drawMarker(canvas, px(wrist), colour, cv2.MARKER_CROSS, 14, 2)
    for index, hand in enumerate(packet["hands"]):
        draw_hand(canvas, hand, RED, f"H{index}")
    title(canvas, f"1  Landmarks: {len(packet['faces'])} faces, {len(packet['hands'])} hands, {len(packet['poses'])} bodies")
    return canvas


def panel_ownership(frame, packet, owned, why, state):
    canvas = frame.copy()
    if state.target_box:
        x, y, w, h = state.target_box
        cv2.rectangle(canvas, px((x, y)), px((x + w, y + h)), CYAN, 2)
        cv2.putText(canvas, "verified patient", (px((x, y))[0], px((x, y))[1] - 6), FONT, 0.45, CYAN, 1, cv2.LINE_AA)
    owned_indices = owned["hand_indices"] if owned else []
    for index, hand in enumerate(packet["hands"]):
        if index in owned_indices:
            carried = owned["carried_hands"][owned_indices.index(index)]
            draw_hand(canvas, hand, YELLOW if carried else GREEN, "carried" if carried else "patient's")
        else:
            draw_hand(canvas, hand, GREY, "not hers")
    if owned is None:
        rows = [f"frame not tied to the patient: {why}"]
    else:
        body = "none" if owned["pose_index"] is None else f"pose P{owned['pose_index']}" + (" (carried by shoulders)" if owned["pose_carried"] else "")
        if owned["hands"]:
            hands = ", ".join("carried by memory" if c else "confirmed this frame" for c in owned["carried_hands"])
        else:
            hands = f"none ({why})" if why else "none"
        rows = [f"body: {body}", f"owned hands: {hands}", f"remembered hands: {len(state.ownership.hands)}"]
    lines(canvas, rows, origin=(8, H - 60), colour=WHITE)
    title(canvas, "2  Who owns the hand: green = confirmed, yellow = carried, grey = others")
    return canvas


def panel_depth(frame, packet, owned, service, disparity=None, note=""):
    if disparity is None:
        disparity = service.depth.disparity(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    scaled = cv2.resize(disparity, (W, H))
    normalised = ((scaled - scaled.min()) / max(1e-6, scaled.max() - scaled.min()) * 255).astype(np.uint8)
    canvas = cv2.applyColorMap(normalised, cv2.COLORMAP_INFERNO)
    entries = depth_mod.hand_depth(disparity, packet["faces"], packet["hands"])
    rows = []
    for index, (hand, entry) in enumerate(zip(packet["hands"], entries)):
        mine = owned is not None and index in owned["hand_indices"]
        colour = GREEN if mine else GREY
        if entry:
            face = packet["faces"][entry["face"]]
            points = face["points"]
            mouth = ((points[5][0] + points[8][0]) / 2, (points[2][1] + points[3][1]) / 2)
            tip = min(depth_mod.TIPS, key=lambda t: (hand[t][0] - mouth[0]) ** 2 + (hand[t][1] - mouth[1]) ** 2)
            sx = hand[tip][0] + depth_mod.TIP_INSET * (hand[0][0] - hand[tip][0])
            sy = hand[tip][1] + depth_mod.TIP_INSET * (hand[0][1] - hand[tip][1])
            cv2.circle(canvas, px((sx, sy)), 5, colour, 2)
            cv2.putText(canvas, f"{entry['front']:+.2f}", (px((sx, sy))[0] + 8, px((sx, sy))[1] - 8), FONT, 0.5, colour, 1, cv2.LINE_AA)
            if mine:
                rows.append(f"patient's hand: front {entry['front']:+.2f}  (0 = at the face, + = in front)")
        elif mine:
            rows.append("patient's hand: no reading (face too small or covered)")
    for face in packet["faces"]:
        x, y, w, h = face["box"]
        cv2.rectangle(canvas, px((x, y)), px((x + w, y + h)), WHITE, 1)
    rows = rows or ["no owned hand to read"]
    lines(canvas, rows, origin=(8, H - 20 * len(rows)), colour=WHITE)
    title(canvas, f"3  Depth (Depth Anything V2): bright = near; the reading at the finger {note}")
    return canvas


def panel_objects(frame, packet, owned, service, found=None, note=""):
    canvas = frame.copy()
    if found is None:
        found = service.objects.detect(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    held = objects_mod.held_objects(found, packet["hands"])
    for item in found:
        x, y, w, h = item["box"]
        cv2.rectangle(canvas, px((x, y)), px((x + w, y + h)), RED, 2)
        cv2.putText(canvas, f"{item['label']} {item['score']:.2f}", (px((x, y))[0], px((x, y))[1] - 6), FONT, 0.5, RED, 1, cv2.LINE_AA)
    rows = []
    for index, (hand, entry) in enumerate(zip(packet["hands"], held)):
        mine = owned is not None and index in owned["hand_indices"]
        draw_hand(canvas, hand, GREEN if mine else GREY)
        if mine:
            rows.append(f"patient's hand holds: {entry['label'] or 'nothing the detector knows'}")
    rows = rows or ["no owned hand"]
    lines(canvas, rows, origin=(8, H - 20 * len(rows)), colour=WHITE)
    title(canvas, f"4  Objects (YOLOX-S, COCO): {', '.join(i['label'] for i in found) or 'none of the watched objects'} {note}")
    return canvas


def panel_detector(frame, packet, owned, det, detector):
    canvas = frame.copy()
    rows = []
    if owned is not None:
        face_lm = ms.full_points(owned["face"], FACE_INDICES)
        mouth = detector.compute_mouth_geometry(face_lm, W, H)
        x1, y1, x2, y2 = [int(v) for v in mouth["rect"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), CYAN, 1)
        lx1, ly1, lx2, ly2 = [int(v) for v in mouth["lower_rect"]]
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), ORANGE, 1)
        centre = (int(mouth["center"][0]), int(mouth["center"][1]))
        cv2.circle(canvas, centre, 4, CYAN, -1)
        for hand, carried in zip(owned["hands"], owned["carried_hands"]):
            features = detector.compute_hand_features(ms.full_points(hand, HAND_INDICES), mouth, W, H)
            tip = min((features["index_tip"], features["thumb_tip"], features["middle_tip"]),
                      key=lambda p: (p[0] - centre[0]) ** 2 + (p[1] - centre[1]) ** 2)
            cv2.line(canvas, (int(tip[0]), int(tip[1])), centre, GREEN, 1)
            grip = "pinch" if features["pinch"] else "loose grip" if features["loose_grip"] else "flat palm" if features["flat_palm"] else "fist" if features["fist"] else "open"
            rows.append(f"fingertip to mouth: {features['fingertip_to_mouth_norm']:.2f} mouth widths  grip: {grip}")
            rows.append(f"mouth covered: {features['mouth_occlusion_score']:.2f}  in zone: {features['in_mouth_zone']}")
            draw_hand(canvas, hand, YELLOW if carried else GREEN)
        rows.append(f"mouth open ratio {mouth['mouth_open_ratio']:.2f}; contact zone < 0.78, exit > 1.12")
    else:
        rows.append("no owned face: the detector gets nothing this frame")
    stage = det.get("stage") or "-"
    rows.insert(0, f"stage {stage}   mouth {'OPEN' if det.get('mouth_open') else 'closed'}   hand near mouth: {'yes' if det.get('hand_near_mouth') else 'no'}")
    lines(canvas, rows, origin=(8, H - 20 * len(rows) - 4), colour=WHITE)
    title(canvas, "5  Intake detector: cyan = mouth zone, orange = lower zone, line = tip to mouth")
    return canvas


def why_not_confirmed(result):
    """The detector's own conditions for its top band (0.82, 'coherent delivery') that this event failed."""
    reasons = []
    if not result.get("delivery_evidence"):
        reasons.append("no holding grip (pinch or loose grip) seen on the way in")
    if result.get("safety_contradiction"):
        reasons.append("a palm covered or touched the mouth")
    if (result.get("completion_reason") or "") == "hand_lost_after_contact":
        reasons.append("the hand was lost at the mouth, no withdrawal seen")
    if (result.get("flat_palm_ratio") or 0) >= 0.75:
        reasons.append("a flat palm most of the time")
    return reasons


def panel_decision(det, event, state, rel_t, verdict, clip="", extra_rows=None):
    canvas = np.full((H, W, 3), 25, dtype=np.uint8)
    rows = [f"t = {rel_t:.2f} s    stage {det.get('stage') or '-'}    confidence {det.get('event_confidence') or 0:.2f}", ""]
    if event is None:
        rows += ["no completed event yet"]
    else:
        result, policy = event
        rows += [f"detector: {result.get('decision')} {result.get('event_confidence', 0):.2f}  {result.get('decision_reason')}",
                 f"  style {result.get('event_style')}, {result.get('completion_reason')}",
                 f"policy:   {policy.get('decision')}  {policy.get('decision_reason')}"]
        if result.get("decision") != "confirmed":
            rows += ["why not 0.82:"] + [f"  - {reason}" for reason in why_not_confirmed(result)]
        else:
            rows += ["the detector's four conditions for 0.82 were all met"]
        rows += [f"flags: gap/carried {'yes' if policy.get('policy', {}).get('ownership_gap') else 'no'} | depth no-contact "
                 f"{'yes' if result.get('depth_no_contact') else 'no'}"
                 + (f" ({result['depth_front_median']:+.2f})" if result.get('depth_front_median') is not None else "")
                 + f" | object {result.get('object_in_hand') or 'none'}"]
    rows += [""] + list(extra_rows or []) + [f"clip verdict so far: {verdict.upper()}",
             f"(grace {ms.OWNERSHIP_GRACE_SECONDS} s, carry {ms.OWNERSHIP_CARRY_SECONDS} s, depth threshold 0.8, "
             f"object veto {os.environ.get('INTAKE_OBJECT_VETO', 'prompt')})"]
    lines(canvas, rows, origin=(10, 40), colour=WHITE, scale=0.46, step=17)
    # The headline, bottom right: the last event's confidence and what it means for the record. 'eaten' only when
    # the policy auto-logs; an uncertain event is 'not eaten' with a note, since the system then asks the patient.
    if event is None:
        score, band = float(det.get("event_confidence") or 0.0), "none"
    else:
        score, band = float(event[0].get("event_confidence") or 0.0), event[1].get("decision", "none")
    label = "eaten" if band == "confirmed" else "not eaten"
    colour = GREEN if band == "confirmed" else YELLOW if band == "uncertain" else RED
    text = f"{score:.2f}  {label}"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.3, 3)
    cv2.putText(canvas, text, (W - text_w - 14, H - 14), cv2.FONT_HERSHEY_DUPLEX, 1.3, colour, 3, cv2.LINE_AA)
    if band == "uncertain":
        note = "unsure: the system asks the patient"
        (note_w, _), _ = cv2.getTextSize(note, FONT, 0.5, 1)
        cv2.putText(canvas, note, (W - note_w - 14, H - 14 - text_h - 10), FONT, 0.5, YELLOW, 1, cv2.LINE_AA)
    title(canvas, f"6  Decision: detector -> policy, and the caps    {clip}  t = {rel_t:.2f} s")
    return canvas


async def run(path, out_dir, stills, video_every):
    service = LandmarkService.get_instance()
    for name, model in (("depth", service.depth), ("objects", service.objects)):
        if model is None:
            raise SystemExit(f"{name} model unavailable")
    engine = service.new_engine()
    detector = PillIngestionDetector()
    registry = ms.MonitorRegistry()
    state = ms.MonitorSession(session_id=str(uuid.uuid4()), generation=str(uuid.uuid4()), u_id=1, intk_id=None,
                              face_label="patient", display_name="patient", mode="observe", client_type="browser")
    latest = {"event": None, "verdict": "none"}
    rank = {"none": 0, "uncertain": 1, "confirmed": 2}
    real_apply = ms.apply_policy

    def observing(result, **kw):
        out = real_apply(result, **kw)
        if result.get("decision") in ("confirmed", "uncertain"):
            latest["event"] = (result, out)
            if rank[out["decision"]] > rank[latest["verdict"]]:
                latest["verdict"] = out["decision"]
        return out

    ms.apply_policy = observing
    stem = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(out_dir, exist_ok=True)
    writer = None
    if video_every:
        writer = cv2.VideoWriter(os.path.join(out_dir, f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15 / video_every, (3 * W, 2 * H))
    wanted = sorted(stills)
    container = av.open(path)
    stream = container.streams.video[0]
    t0, next_t, seq, rendered = None, 0.0, 0, 0
    import time as _time
    now0 = _time.monotonic()
    for frame in container.decode(stream):
        if frame.time is None:
            continue
        t0 = frame.time if t0 is None else t0
        rel_t = frame.time - t0
        if rel_t + 1e-6 < next_t:
            continue
        next_t += 1 / 15
        img = frame.to_image().resize((W, round(frame.height * W / frame.width)), Image.Resampling.BILINEAR)
        if img.height != H:
            img = img.resize((W, H), Image.Resampling.BILINEAR)
        seq += 1
        packet = engine.process(img, seq, (1000.0 + rel_t) * 1000.0)
        faces = packet["faces"]
        now = _time.monotonic()
        if faces and len(faces) < 4:
            big = max(faces, key=lambda f: f["box"][2] * f["box"][3])
            state.target_box, state.identity_hits, state.verified_at, state.identity_status = big["box"], 2, now, "verified"
        else:
            state.target_box, state.identity_hits = None, 0
        owned, why = ms.select_owned_observations(faces, packet["poses"], packet["hands"], state.target_box,
                                                  memory=state.ownership, timestamp=1000.0 + rel_t, explain=True)
        payload = LandmarkPayload(session_id=state.session_id, generation=state.generation, **packet)
        pub = await registry.landmarks(state, payload.model_dump())
        det = pub.get("detector") or {}
        still_due = wanted and rel_t + 1e-6 >= wanted[0]
        video_due = writer is not None and seq % video_every == 0
        if not (still_due or video_due):
            continue
        frame_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        panels = [panel_landmarks(frame_bgr, packet), panel_ownership(frame_bgr, packet, owned, why, state),
                  panel_depth(frame_bgr, packet, owned, service), panel_objects(frame_bgr, packet, owned, service),
                  panel_detector(frame_bgr, packet, owned, det, detector),
                  panel_decision(det, latest["event"], state, rel_t, latest["verdict"], os.path.basename(path))]
        grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
        if still_due:
            wanted.pop(0)
            out = os.path.join(out_dir, f"{stem}_{rel_t:.1f}s.jpg")
            cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("wrote", out)
        if video_due:
            writer.write(grid)
            rendered += 1
    container.close()
    if writer is not None:
        writer.release()
        print(f"wrote {os.path.join(out_dir, stem + '.mp4')}: {rendered} frames in {_time.monotonic() - now0:.0f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("mode", choices=("still", "video"))
    parser.add_argument("items", nargs="+", help="still: clip time [clip time ...]; video: clip")
    parser.add_argument("--every", type=int, default=2, help="video: render every Nth 15-fps frame")
    args = parser.parse_args()
    if args.mode == "still":
        clips = {}
        for clip, when in zip(args.items[::2], args.items[1::2]):
            clips.setdefault(clip, []).append(float(when))
        for clip, times in clips.items():
            asyncio.run(run(clip, args.out, times, 0))
    else:
        asyncio.run(run(args.items[0], args.out, [], args.every))


if __name__ == "__main__":
    main()
