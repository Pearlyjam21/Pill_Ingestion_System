"""Offline evaluation of the MedAiCarePlus live pill-intake pipeline on labelled video clips.

Runs the system's own code, unmodified, from /src (C:\\medcareai\\MedAiCarePlus mounted read-only):
  video frame -> LandmarkService VisionEngine (ONNX face/hand/pose, as for Reachy frames)
  -> LandmarkPayload validation -> MonitorRegistry.landmarks (observe mode)
  -> select_owned_observations -> IntakeDetectionService.process_frame -> apply_policy.

The only stand-in is identity: the live system verifies the enrolled patient with OpenVINO face recognition.
Here, each frame, the largest MediaPipe face is treated as the verified patient (the foreground person in
every clip), and a frame with 4+ faces fails identity, as vision() does ("ambiguous").

Usage (inside the medcareai2-app image):
  python -I -B run_intake_eval.py --data /data --out /work/out/run1 --fps 15 --width 640 --workers 8
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/src")
os.environ.setdefault("INTAKE_V1_COLLECT", "0")             # as in the live container
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")

BAND_RANK = {"none": 0, "uncertain": 1, "confirmed": 2}


def label_of(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("t_"):
        return "took"
    if stem.startswith("f_"):
        return "not_taken"
    if stem == "1_a2":          # assumed to be t_a2 (t_a2 is missing from the t_a1..t_a4 sequence)
        return "took"
    return "unknown"


def run_video(path: str, rel: str, fps: float, width: int, grace: float = 0.0) -> dict:
    import av
    from PIL import Image

    from app.routers.api_monitor import LandmarkPayload
    from app.services import monitor_service as ms
    from app.services.landmark_service import LandmarkService

    svc = LandmarkService.get_instance()
    if svc.models is None:
        raise RuntimeError(f"landmark models unavailable: {svc.error}")
    engine = svc.new_engine()

    events, resets = [], []
    current = {"t": None, "seq": None}
    real_apply_policy = ms.apply_policy

    rejections = []

    def observing_apply_policy(result, **kw):
        out = real_apply_policy(result, **kw)
        if str(result.get("decision_reason") or "").endswith("_rejected"):
            rejections.append({k: result.get(k) for k in (
                "decision_reason", "mouth_open_before", "mouth_open_during", "mouth_open_after",
                "peak_mouth_open_ratio", "peak_mouth_open_delta", "delivery_evidence", "pre_approach_open_ratio",
                "contact_distance", "peak_mouth_occlusion", "flat_palm_ratio", "safety_contradiction")}
                              | {"t": current["t"]})
        if result.get("reset_reason"):
            resets.append({"t": current["t"], "frame_seq": current["seq"], "reason": result["reset_reason"],
                           "stage": result.get("stage")})
        if BAND_RANK.get(str(result.get("decision") or "none"), 0) > 0:
            pol = out.get("policy") or {}
            events.append({
                "t": current["t"], "frame_seq": current["seq"],
                "detector_decision": result.get("decision"), "detector_reason": result.get("decision_reason"),
                "decision": out.get("decision"), "policy_reason": out.get("decision_reason"),
                "event_confidence": round(float(result.get("event_confidence") or 0), 4),
                "event_style": result.get("event_style"), "completion_reason": result.get("completion_reason"),
                "safety_contradiction": result.get("safety_contradiction"),
                "delivery_evidence": result.get("delivery_evidence"),
                "peak_mouth_occlusion": result.get("peak_mouth_occlusion"),
                "peak_mouth_open_ratio": result.get("peak_mouth_open_ratio"),
                "peak_mouth_open_delta": result.get("peak_mouth_open_delta"),
                "tongue_support": result.get("tongue_support"),
                "depth_samples": result.get("depth_samples"),
                "depth_front_median": result.get("depth_front_median"),
                "depth_no_contact": result.get("depth_no_contact"),
                "object_in_hand": result.get("object_in_hand"),
                "object_samples": result.get("object_samples"),
                "pre_approach_open_ratio": result.get("pre_approach_open_ratio"),
                "pre_approach_samples": result.get("pre_approach_samples"),
                "event_id": pol.get("event_id"),
            })
        return out

    ms.apply_policy = observing_apply_policy   # observation only: returns exactly what the real policy returns

    # Counterfactual (only when grace > 0): the system resets the detector on the FIRST frame whose hands/body
    # can't be tied to the patient during an active stage. With grace > 0 that reset is deferred until ownership
    # has been missing for `grace` seconds of video time. grace == 0 leaves the system's behaviour untouched.
    real_reset = ms._new_detector_session
    pending = {"reset": False, "gap_since": None}

    async def deferred_reset(state_):
        pending["reset"] = True

    if grace > 0:
        ms._new_detector_session = deferred_reset

    trace = []
    counters = {"frames": 0, "no_face": 0, "crowd_4plus_faces": 0, "verified": 0, "owned": 0, "owned_hand": 0}

    async def main():
        registry = ms.MonitorRegistry()
        state = ms.MonitorSession(session_id=str(uuid.uuid4()), generation=str(uuid.uuid4()), u_id=1,
                                  intk_id=None, face_label="patient", display_name="patient",
                                  mode="observe", client_type="browser")
        container = av.open(path)
        stream = container.streams.video[0]
        t0, next_t, seq = None, 0.0, 0
        started = time.time()
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            t = float(frame.time)
            if t0 is None:
                t0 = t
            rel_t = t - t0
            if rel_t + 1e-6 < next_t:
                continue
            next_t += 1.0 / fps
            img = frame.to_image()
            if width and img.width > width:
                img = img.resize((width, round(img.height * width / img.width)), Image.Resampling.BILINEAR)
            seq += 1
            current["t"], current["seq"] = round(rel_t, 3), seq
            # Capture clock offset so no timestamp is 0.
            packet = engine.process(img, seq, (1000.0 + rel_t) * 1000.0)
            faces = packet["faces"]
            counters["frames"] += 1
            # Identity stand-in (see module docstring).
            now = time.monotonic()
            if faces and len(faces) < 4:
                big = max(faces, key=lambda f: f["box"][2] * f["box"][3])
                state.target_box, state.identity_hits, state.verified_at = big["box"], 2, now
                state.identity_status = "verified"
                counters["verified"] += 1
            else:
                state.target_box, state.identity_hits = None, 0
                counters["no_face" if not faces else "crowd_4plus_faces"] += 1
            owned, why = ms.select_owned_observations(faces, packet["poses"], packet["hands"], state.target_box,
                                                      memory=state.ownership, timestamp=1000.0 + rel_t, explain=True)
            depth_entries = packet.get("hand_depth")
            if depth_entries is not None:
                counters["depth_frames"] = counters.get("depth_frames", 0) + 1
            owned_depth = ([depth_entries[i] if i < len(depth_entries) else None for i in owned["hand_indices"]]
                           if owned and depth_entries is not None else None)
            object_entries = packet.get("hand_objects")
            if object_entries is not None:
                counters["object_frames"] = counters.get("object_frames", 0) + 1
            owned_objects = ([object_entries[i] if i < len(object_entries) else None for i in owned["hand_indices"]]
                             if owned and object_entries is not None else None)
            if owned:
                counters["owned"] += 1
                if owned["hands"]:
                    counters["owned_hand"] += 1
                    if owned["carried"]:
                        counters["owned_hand_carried"] = counters.get("owned_hand_carried", 0) + 1
                elif why:
                    counters["no_hand:" + why] = counters.get("no_hand:" + why, 0) + 1
            else:
                counters["unowned:" + why] = counters.get("unowned:" + why, 0) + 1
            if grace > 0:
                if owned:
                    pending["reset"], pending["gap_since"] = False, None
                else:
                    if pending["gap_since"] is None:
                        pending["gap_since"] = rel_t
                    if pending["reset"] and rel_t - pending["gap_since"] >= grace:
                        await real_reset(state)
                        pending["reset"] = False
                        resets.append({"t": round(rel_t, 3), "frame_seq": seq, "reason": "ownership_lost_past_grace"})
            payload = LandmarkPayload(session_id=state.session_id, generation=state.generation, **packet)
            pub = await registry.landmarks(state, payload.model_dump())
            det = pub.get("detector") or {}
            trace.append({"t": round(rel_t, 3), "seq": seq, "faces": len(faces), "hands": len(packet["hands"]),
                          "poses": len(packet["poses"]), "owned": bool(owned), "why_not": why,
                          "owned_hands": len(owned["hands"]) if owned else 0,
                          "carried": bool(owned and owned["carried"]),
                          "stage": det.get("stage"), "decision": det.get("decision"),
                          "conf": det.get("event_confidence"), "mouth_open": det.get("mouth_open"),
                          "hand_near_mouth": det.get("hand_near_mouth"),
                          "depth": depth_entries is not None, "hd": owned_depth,
                          "objs": packet.get("objects"), "ho": owned_objects})
        container.close()
        return state, time.time() - started

    state, elapsed = asyncio.run(main())
    best = max((e["decision"] for e in events), key=lambda b: BAND_RANK.get(b, 0), default="none")
    best_detector = max((e["detector_decision"] for e in events), key=lambda b: BAND_RANK.get(b, 0), default="none")
    stages = sorted({row["stage"] for row in trace if row["stage"]})
    return {
        "video": rel, "label": label_of(rel), "fps": fps, "width": width, "grace": grace,
        "verdict": best, "detector_verdict": best_detector,
        "events": events, "rejections": rejections, "resets": resets, "counters": counters, "stages_seen": stages,
        "landmark_fps": state.landmark_fps, "degraded_at_end": state.degraded,
        "extra_events": state.extra_events, "seconds": round(elapsed, 1), "trace": trace,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grace", type=float, default=0.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--depth", default="", help="depth model file (ONNX); off when empty")
    ap.add_argument("--depth-size", type=int, default=0, help="DEPTH_INPUT_SIZE override (long side, px)")
    ap.add_argument("--depth-every", type=int, default=0, help="DEPTH_EVERY override (every Nth frame)")
    ap.add_argument("--objects", default="", help="object detector file (YOLOX ONNX); off when empty")
    ap.add_argument("--objects-every", type=int, default=0, help="OBJECT_EVERY override (every Nth frame)")
    ap.add_argument("--objects-score", type=float, default=0.0, help="OBJECT_SCORE override")
    ap.add_argument("--object-veto", default="", choices=("", "prompt", "drop"), help="INTAKE_OBJECT_VETO")
    args = ap.parse_args()
    # Hand depth is off unless asked for: the server's default model path (/src/models/depth/...) is in the mount,
    # so the environment has to point elsewhere for a run without it. Set before the worker processes fork.
    os.environ["DEPTH_MODEL_PATH"] = args.depth or "/nonexistent/depth.onnx"
    if args.depth_size:
        os.environ["DEPTH_INPUT_SIZE"] = str(args.depth_size)
    if args.depth_every:
        os.environ["DEPTH_EVERY"] = str(args.depth_every)
    os.environ["OBJECT_MODEL_PATH"] = args.objects or "/nonexistent/objects.onnx"
    if args.objects_every:
        os.environ["OBJECT_EVERY"] = str(args.objects_every)
    if args.objects_score:
        os.environ["OBJECT_SCORE"] = str(args.objects_score)
    if args.object_veto:
        os.environ["INTAKE_OBJECT_VETO"] = args.object_veto

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(p for p in data.rglob("*.mp4"))
    if args.only:
        videos = [p for p in videos if args.only in str(p)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_video, str(p), str(p.relative_to(data)).replace("\\", "/"), args.fps,
                               args.width, args.grace): p for p in videos}
        for fut in as_completed(futures):
            p = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:  # report, never hide, a failed clip
                res = {"video": str(p.relative_to(data)), "label": label_of(p.name), "error": repr(exc)}
            results.append(res)
            name = res["video"].replace("/", "__")
            (out / f"{name}.json").write_text(json.dumps(res, indent=1))
            ev = res.get("events", [])
            print(f"{res['video']:<22} label={res['label']:<9} verdict={res.get('verdict', 'ERROR'):<9} "
                  f"events={len(ev)} " + ("; ".join(f"{e['decision']}@{e['t']}s c={e['event_confidence']} "
                                                    f"({e['detector_decision']}/{e['detector_reason']})" for e in ev))
                  + (f" ERROR {res['error']}" if "error" in res else ""), flush=True)
    depth = {"model": args.depth or None, "size": os.environ.get("DEPTH_INPUT_SIZE"),
             "every": os.environ.get("DEPTH_EVERY")}
    objects = {"model": args.objects or None, "every": os.environ.get("OBJECT_EVERY"),
               "score": os.environ.get("OBJECT_SCORE"), "veto": os.environ.get("INTAKE_OBJECT_VETO")}
    summary = [{**{k: v for k, v in r.items() if k != "trace"}, "depth": depth, "objects": objects}
               for r in sorted(results, key=lambda r: r["video"])]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
