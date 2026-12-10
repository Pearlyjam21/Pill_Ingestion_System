"""The intake eval (run_intake_eval.run_video, unchanged) with a preprocessing step in front of the landmark models:

  crop      a fixed window around the patient (harness/patient_crop.py), cut from the frame at the robot camera's
            1280 px width and resized to 640 px wide: a digital zoom on the patient
  mask      Microsoft DAViD's soft foreground matte (Base) on the 640 px frame; everything that is not a person is
            painted mid-grey: frame * alpha + grey * (1 - alpha)
  cropmask  crop, then mask the crop
  patientmask   only the patient: the pose landmark model's own per-person segmentation output (Identity_2, a
                256x256 mask in the pose crop, never read by the server) for the patient's pose, warped back to the
                frame; everything else is painted grey. A second engine on the untouched frame finds the patient
                (largest face) and their pose (nose inside the face box), so the mask is the same frame's (ideal).
                No patient pose on a frame: the frame is left as it is.
  patientmatte  DAViD's soft matte, but only inside the patient's pose mask grown by DILATE_FRACTION of the frame
                width: DAViD's edges, the pose model's choice of person. Needs a matte per frame, like mask.
  neighbourmask the control for patientmask: grey only the OTHER people's pose masks (where they do not cover the
                patient's), and leave the room and the patient untouched. Separates "no neighbours" from "a flat
                grey world", which the palm detector never saw in training.

--mask-every N recomputes the matte every N frames and reuses it in between. N = 1 is the ideal (a matte for every
frame; offline only). The server's CPU affords one DAViD run per 1.8 s (harness/david_probe.py: 4 threads), which at
15 fps is N = 27: the realistic live version, whose matte lags a moving hand.

A clip with no crop window is resized exactly as run_intake_eval.py does (native -> 640), so its frames, and its
verdict, are the baseline's.

Usage (inside the medcareai2-app image; /src = the server code, /work = C:/pilldetector):
  python -I -B /work/harness/preprocess_eval.py --mode crop --boxes /work/results/patient_boxes.json \
      --data /data --out /work/results/W1_crop99 --workers 8
  python -I -B /work/harness/preprocess_eval.py --mode mask --mask-every 1 --normal-only \
      --data /data --out /work/results/W2_mask33 --workers 4 --mask-threads 7
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/work/harness")
import run_intake_eval as rie  # noqa: E402  (puts /src on the path, sets the eval's environment defaults)

MATTE_MODEL = "/work/models/david/foreground-segmentation-model-vitb16_384.onnx"
ROBOT_WIDTH = 1280   # the Reachy Mini Wireless streams 1280x720: the crop is cut at this resolution
WIDTH = 640          # what the landmark models get, as in the baseline
GREY = 128.0
DILATE_FRACTION = 0.04   # patientmatte: the pose mask grown by this fraction of the frame width
_SESSION = {}


class PatientMasker:
    """A second landmark engine on the untouched frames; per frame, the patient's pose segmentation mask in frame
    pixels (H, W) in [0, 1], or None when no pose belongs to the patient's face."""

    def __init__(self, engine):
        import threading

        self.engine = engine
        pose = engine.trackers["pose"]
        pose.run_every = 1                                   # a fresh mask every frame
        self.mask_name = pose.landmarker.output_named_by_size(256 * 256)
        self.size = pose.spec.landmark_size
        self._by_points = {}
        model = pose.landmarker                              # shared by every engine of this process: wrap it once
        if "local" not in _SESSION:
            _SESSION["local"] = threading.local()
        if not getattr(model, "_keeps_outputs", False):
            run, local = model.run, _SESSION["local"]

            def run_and_keep(tensor):                        # unchanged outputs; remembers this thread's last ones
                out = run(tensor)
                local.out = out
                return out

            model.run, model._keeps_outputs = run_and_keep, True
        landmarks, step = pose.landmarks, pose.step          # this engine's own tracker

        def landmarks_and_mask(image, roi):
            presence, points = landmarks(image, roi)
            self._by_points[id(points)] = (roi, _SESSION["local"].out[self.mask_name])
            return presence, points

        def step_and_keep(image):
            found = step(image)
            self.found = found
            return found

        pose.landmarks, pose.step = landmarks_and_mask, step_and_keep

    def mask(self, image, frame_seq, timestamp_ms):
        import math

        self._by_points.clear()
        self.others = []
        packet = self.engine.process(image, frame_seq, timestamp_ms)
        W, H = image.size
        if not packet["faces"]:
            return None
        x, y, w, h = max(packet["faces"], key=lambda f: f["box"][2] * f["box"][3])["box"]
        best = None
        for points in self.found:
            nx, ny = points[0, 0] / W, points[0, 1] / H         # pose landmark 0 = nose
            if x <= nx <= x + w and y <= ny <= y + h:
                distance = math.hypot(nx - (x + w / 2), ny - (y + h / 2))
                if best is None or distance < best[0]:
                    best = (distance, points)
        if best is None or id(best[1]) not in self._by_points:
            return None
        self.others = [self._warp(*self._by_points[id(p)], W, H) for p in self.found
                       if p is not best[1] and id(p) in self._by_points]   # everyone else's masks, for neighbourmask
        return self._warp(*self._by_points[id(best[1])], W, H)

    def _warp(self, roi, raw, W, H):
        """A pose crop's 256x256 segmentation logits -> probability mask in frame pixels."""
        import numpy as np
        from PIL import Image

        from app.services.landmarks import geometry as geo

        logits = np.asarray(raw, dtype=np.float32).reshape(256, 256)
        prob = 0.5 * (1.0 + np.tanh(logits / 2.0))                   # sigmoid: the model outputs logits
        a, b, c, d, e, f = geo.crop_coefficients(roi, self.size)   # crop pixel -> frame pixel
        det = a * e - b * d
        inverse = (e / det, -b / det, (b * f - c * e) / det, -d / det, a / det, (c * d - a * f) / det)
        scale = self.size / 256.0                                    # the mask is 256 px, like the crop
        inverse = tuple(v / scale for v in inverse)
        warped = Image.fromarray(prob, mode="F").transform((W, H), Image.Transform.AFFINE, inverse,
                                                            resample=Image.Resampling.BILINEAR, fillcolor=0.0)
        return np.clip(np.asarray(warped, dtype=np.float32), 0.0, 1.0)


def david_matte(rgb, threads):
    """RGB uint8 (H, W, 3) -> soft person matte (H, W) in [0, 1], as DAViD's runtime computes it."""
    import cv2
    import numpy as np
    import onnxruntime as ort

    if "matte" not in _SESSION:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        _SESSION["matte"] = ort.InferenceSession(MATTE_MODEL, options, providers=["CPUExecutionProvider"])
    session = _SESSION["matte"]
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(bgr, top, side - h - top, left, side - w - left, cv2.BORDER_REPLICATE)
    tensor = np.ascontiguousarray(np.transpose(cv2.resize(square, (512, 512), interpolation=cv2.INTER_LINEAR),
                                               (2, 0, 1))[None], dtype=np.float32)
    raw = session.run(None, {session.get_inputs()[0].name: tensor})[0][0, 0]
    full = cv2.resize(raw, (side, side), interpolation=cv2.INTER_CUBIC)[top:top + h, left:left + w]
    return np.clip(full, 0.0, 1.0)


def run_clip(path, rel, fps, mode, box, mask_every, mask_threads, matte_cache=""):
    import numpy as np
    from PIL import Image

    from app.services.landmark_service import LandmarkService

    # a worker runs several clips: patch the unpatched factory each time, never the previous clip's wrapper
    original_new_engine = _SESSION.setdefault("new_engine", LandmarkService.new_engine)
    state = {"matte": None, "masks": 0, "patient_masked": 0, "no_patient_mask": 0}
    if mode in ("patientmask", "patientmatte", "neighbourmask"):
        state["masker"] = PatientMasker(original_new_engine(LandmarkService.get_instance()))
    cached = None
    if matte_cache:   # mattes precomputed for these exact frames (david_matte_cache.py): {frame seq: uint8 matte}
        with np.load(Path(matte_cache) / f"{rel.replace('/', '__')}.npz") as z:
            cached = dict(zip(z["seqs"].tolist(), z["mattes"]))

    def matte_for(img, frame_seq):
        if cached is None:
            return david_matte(np.asarray(img), mask_threads)
        matte = cached[frame_seq].astype(np.float32) / 255.0
        if matte.shape != (img.height, img.width):
            raise ValueError(f"cached matte {matte.shape} does not fit frame {img.size} (seq {frame_seq})")
        return matte

    def preprocess(image, frame_seq, timestamp_ms):
        img = image
        if mode in ("crop", "cropmask") and box:
            if img.width > ROBOT_WIDTH:
                img = img.resize((ROBOT_WIDTH, round(img.height * ROBOT_WIDTH / img.width)), Image.Resampling.BILINEAR)
            W, H = img.size
            img = img.crop((round(box[0] * W), round(box[1] * H), round(box[2] * W), round(box[3] * H)))
        if img.width != WIDTH:   # no crop: native -> 640 exactly as run_intake_eval does
            img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.Resampling.BILINEAR)
        if mode in ("mask", "cropmask"):
            if state["matte"] is None or (frame_seq - 1) % mask_every == 0:
                state["matte"] = matte_for(img, frame_seq)
                state["masks"] += 1
            alpha = state["matte"][..., None]
            img = Image.fromarray((np.asarray(img, dtype=np.float32) * alpha + GREY * (1.0 - alpha)).astype(np.uint8))
        if mode in ("patientmask", "patientmatte", "neighbourmask"):
            patient = state["masker"].mask(img, frame_seq, timestamp_ms)
            if patient is None:
                state["no_patient_mask"] += 1
                return img
            state["patient_masked"] += 1
            if mode == "neighbourmask":   # grey only the other people; the room and the patient stay as they are
                if not state["masker"].others:
                    return img
                others = np.max(np.stack(state["masker"].others), axis=0)
                patient = 1.0 - others * (1.0 - patient)
            if mode == "patientmatte":
                import cv2

                k = max(3, int(DILATE_FRACTION * img.width) | 1)
                grown = cv2.dilate((patient > 0.5).astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32)
                patient = matte_for(img, frame_seq) * grown
                state["masks"] += 1
            alpha = patient[..., None]
            img = Image.fromarray((np.asarray(img, dtype=np.float32) * alpha + GREY * (1.0 - alpha)).astype(np.uint8))
        return img

    def new_engine(self):
        engine = original_new_engine(self)
        process = engine.process
        engine.process = lambda image, frame_seq, timestamp_ms: process(preprocess(image, frame_seq, timestamp_ms),
                                                                         frame_seq, timestamp_ms)
        return engine

    LandmarkService.new_engine = new_engine
    result = rie.run_video(path, rel, fps, 0, 0.0)   # width 0: frames arrive at native size, preprocess() sizes them
    result["preprocess"] = {"mode": mode, "box": box, "mask_every": mask_every, "mattes": state["masks"],
                            "patient_masked": state["patient_masked"], "no_patient_mask": state["no_patient_mask"]}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("crop", "mask", "cropmask", "patientmask", "patientmatte", "neighbourmask"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boxes", default="", help="patient_crop.py output (crop modes)")
    ap.add_argument("--mask-every", type=int, default=1)
    ap.add_argument("--mask-threads", type=int, default=7)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--normal-only", action="store_true", help="skip the lighting/ copies")
    ap.add_argument("--boxed-only", action="store_true", help="only the clips that have a crop window in --boxes")
    ap.add_argument("--matte-cache", default="", help="david_matte_cache.py output: precomputed full-frame mattes")
    ap.add_argument("--resume", action="store_true",
                    help="keep the clips already finished in --out (a result with a verdict) and run only the rest")
    args = ap.parse_args()
    if args.matte_cache and args.mode in ("crop", "cropmask"):
        raise SystemExit("--matte-cache holds full-frame mattes; the crop modes need mattes of the crop")
    os.environ["DEPTH_MODEL_PATH"] = "/nonexistent/depth.onnx"     # as run_intake_eval with no --depth/--objects
    os.environ["OBJECT_MODEL_PATH"] = "/nonexistent/objects.onnx"
    boxes = json.loads(Path(args.boxes).read_text()) if args.boxes else {}
    if args.mode in ("crop", "cropmask") and not boxes:
        raise SystemExit("--boxes is required for the crop modes")

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(data.rglob("*.mp4"))
    if args.only:
        videos = [p for p in videos if args.only in str(p)]
    if args.normal_only:
        videos = [p for p in videos if "lighting" not in p.relative_to(data).parts]
    if args.boxed_only:
        videos = [p for p in videos
                  if (boxes.get(str(p.relative_to(data)).replace("\\", "/")) or {}).get("box") is not None]
    results = []
    if args.resume:   # the harness is deterministic, so a finished clip's result is the one a rerun would give
        for p in list(videos):
            done = out / f"{str(p.relative_to(data)).replace(chr(92), '/').replace('/', '__')}.json"
            if done.exists() and "verdict" in (previous := json.loads(done.read_text())):
                results.append(previous)
                videos.remove(p)
        print(f"resume: {len(results)} clips kept, {len(videos)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for p in videos:
            rel = str(p.relative_to(data)).replace("\\", "/")
            box = (boxes.get(rel) or {}).get("box")
            futures[pool.submit(run_clip, str(p), rel, args.fps, args.mode, box, args.mask_every,
                                args.mask_threads, args.matte_cache)] = (p, rel)
        for fut in as_completed(futures):
            p, rel = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:  # report, never hide, a failed clip
                res = {"video": rel, "label": rie.label_of(p.name), "error": repr(exc)}
            results.append(res)
            (out / f"{rel.replace('/', '__')}.json").write_text(json.dumps(res, indent=1))
            ev = res.get("events", [])
            print(f"{res['video']:<34} label={res['label']:<9} verdict={res.get('verdict', 'ERROR'):<9} "
                  f"events={len(ev)} " + ("; ".join(f"{e['decision']}@{e['t']}s c={e['event_confidence']} "
                                                    f"({e['detector_decision']}/{e['detector_reason']})" for e in ev))
                  + (f" ERROR {res['error']}" if "error" in res else ""), flush=True)
    summary = [{k: v for k, v in r.items() if k != "trace"} for r in sorted(results, key=lambda r: r["video"])]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
