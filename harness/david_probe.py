"""Microsoft DAViD (Base models: soft foreground matte, relative depth, surface normals) next to the server's own
landmarks and its Depth Anything V2 `front` reading, on hand-picked frames of the pill-intake clips.

Question it answers: would DAViD tell the intake detector something it cannot already see -- whether a hand at the
mouth is a pill going in, whose hand it is, or whether a pill is in the hand?

Models (MIT, https://github.com/microsoft/DAViD, ICCV 2025), in models/david/ (git-ignored, 449 MB each):
  foreground-segmentation-model-vitb16_384.onnx, depth-model-vitb16_384.onnx, normal-model-vitb16_384.onnx
  from https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/<name>
Input [batch, 3, 512, 512] BGR in [0, 1], the frame padded square with replicated borders (DAViD's runtime/utils.py,
vendored below). Outputs: matte [b, 1, 512, 512], depth [b, 512, 512], normals [b, 3, 512, 512].

Depth sign: the raw depth output is LARGER FOR NEARER surfaces on these clips (the nose reads nearer than the face,
the people behind read farther, and it correlates positively with Depth Anything V2's disparity: `corr_dav2` below),
although DAViD's own runtime negates it with is_inverse=True. This script uses the raw output, so positive = nearer.

Usage (inside the medcareai2-app image):
  MSYS_NO_PATHCONV=1 docker run --rm -v "C:/medcareai/MedAiCarePlus:/src:ro" \
    -v "C:/Users/Pearl/Downloads/pillintakeai:/data:ro" -v "C:/pilldetector:/work" -w /work \
    --entrypoint python medcareai2-app -I -B /work/harness/david_probe.py
Writes results/david_probe/probe.json and one panel image per frame.

Three DAViD inputs per frame:
  full640  the 640 px frame the server sees, padded square, resized to 512
  crop640  a square crop of that frame around the patient's face and the hand in question, upsampled to 512
  cropnat  the same crop from the native 1920 px video frame (the best case; the robot only sends 640x360)
"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "/src")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/work/models/depth/model.onnx")
os.environ.setdefault("DEPTH_EVERY", "1")

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image  # noqa: E402

from app.services.landmark_service import LandmarkService  # noqa: E402
from app.services.landmarks import depth as dav2  # noqa: E402

MODELS = {
    "matte": "/work/models/david/foreground-segmentation-model-vitb16_384.onnx",
    "depth": "/work/models/david/depth-model-vitb16_384.onnx",
    "normal": "/work/models/david/normal-model-vitb16_384.onnx",
}
OUT = "/work/results/david_probe"
ROI = 512

# (clip, seconds, what the frame shows, pill box in native 1920x1080 pixels or None). Contact frames are AT_MOUTH
# frames of results/V_final_check99 where the face model still finds the face.
FRAMES = [
    ("real/t_a3.mp4", 1.21, "pill in open palm", (1120, 880, 1200, 925)),
    ("real/t_w1.mp4", 2.14, "pill in open palm", (1085, 893, 1152, 932)),
    ("real/t_g4.mp4", 7.62, "intake: pinch at lips", None),
    ("real/t_a3.mp4", 2.40, "intake: palm to mouth", None),
    ("real/t_w1.mp4", 2.94, "intake: palm to mouth", None),
    ("real/t_g1.mp4", 1.952, "intake: palm to mouth", None),
    ("real/t_a1.mp4", 1.76, "intake: palm to mouth", None),
    ("f_canva1.mp4", 2.0, "no intake: cough behind hand", None),
    ("real/f_w1.mp4", 4.36, "no intake: phone at cheek", None),
    ("real/f_w2.mp4", 2.02, "no intake: laugh, hand over mouth", None),
    ("real/f_g3.mp4", 3.27, "no intake: yawn, hand by face", None),
]

# compact packet indices (app/services/landmarks/packets.py)
F_NOSE, F_ULIP, F_LLIP, F_LMOUTH, F_RMOUTH = 0, 2, 3, 5, 8
H_WRIST, H_INDEX_MCP, H_PINKY_MCP = 0, 2, 10
TIPS = (1, 4, 7)


# --- DAViD runtime/utils.py (MIT, Copyright (c) Microsoft Corporation), condensed ---------------------------------
def prepare_image_for_model(image, roi_size=ROI):
    h, w = image.shape[:2]
    pad = (0, 0, 0, 0)
    if h < w:
        pad = ((w - h) // 2, 0, w - h - (w - h) // 2, 0)
    elif h > w:
        pad = (0, (h - w) // 2, 0, h - w - (h - w) // 2)
    padded = cv2.copyMakeBorder(image, pad[0], pad[2], pad[1], pad[3], borderType=cv2.BORDER_REPLICATE)
    square = padded.shape[:2]
    while padded.shape[1] > roi_size * 3 and padded.shape[0] > roi_size * 3:
        padded = cv2.pyrDown(padded)
    return cv2.resize(padded, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR), (square, pad)


def composite_model_output_to_image(output, meta, interp_mode=cv2.INTER_CUBIC):
    (sh, sw), (ph, pw, ph2, pw2) = meta
    full = cv2.resize(output, (sw, sh), interpolation=interp_mode)
    if ph or ph2:
        return full[ph:sh - ph2, :]
    if pw or pw2:
        return full[:, pw:sw - pw2]
    return full
# -------------------------------------------------------------------------------------------------------------------


def frames_at(path, when, runup=1.0, fps=15.0):
    """The native frame at `when` s, its 640 px copy, and the 640 px frames of the `runup` s before it at `fps`, so
    the landmark models track the face as they do in the harness (fed one cold frame, they lose a covered face)."""
    container = av.open(path)
    stream = container.streams.video[0]
    t0, before, next_t = None, [], max(0.0, when - runup)
    small_of = lambda im: im.resize((640, round(im.height * 640 / im.width)), Image.Resampling.BILINEAR)  # noqa: E731
    for frame in container.decode(stream):
        if frame.time is None:
            continue
        t0 = frame.time if t0 is None else t0
        rel = frame.time - t0
        if rel >= when:
            native = frame.to_image()
            container.close()
            return native, small_of(native), before
        if rel >= next_t:
            before.append((rel, small_of(frame.to_image())))
            next_t += 1.0 / fps
    raise SystemExit(f"{path}: no frame at {when}")


def session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def run_david(sessions, rgb):
    """RGB uint8 image -> matte (H, W), depth (H, W, nearer = larger), unit normals (H, W, 3) at the image's size."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32) / 255.0
    square, meta = prepare_image_for_model(bgr)
    tensor = np.ascontiguousarray(np.transpose(square, (2, 0, 1))[None], dtype=np.float32)
    out, times = {}, {}
    for name, sess in sessions.items():
        start = time.perf_counter()
        raw = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
        times[name] = round(time.perf_counter() - start, 3)
        if name == "depth":
            out[name] = composite_model_output_to_image(raw[0], meta)
        elif name == "matte":
            out[name] = np.clip(composite_model_output_to_image(raw[0, 0], meta), 0, 1)
        else:
            n = composite_model_output_to_image(np.transpose(raw[0], (1, 2, 0)), meta)
            out[name] = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    return out, times


def hull_mask(points, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.array(points, np.float32).astype(np.int32)), 1)
    return mask.astype(bool)


def median_patch(img, x, y, r):
    rows, cols = img.shape[:2]
    cx, cy = int(round(x)), int(round(y))
    if not (0 <= cx < cols and 0 <= cy < rows):
        return None
    patch = img[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
    return float(np.median(patch)) if patch.size else None


def palm_centre(hand):
    return tuple(np.mean([hand[H_WRIST], hand[H_INDEX_MCP], hand[H_PINKY_MCP]], axis=0))


def measure(maps, face, hands, focus, pill_box, size):
    """One input variant. Depth numbers are in units of the face's own depth relief (5th-95th percentile spread of
    the visible face, roughly nose tip to cheek), positive = nearer the camera than the face's median."""
    rows, cols = size
    matte, dep, nor = maps["matte"], maps["depth"], maps["normal"]
    fx0, fy0, fx1, fy1 = face["box"]
    fx0, fy0 = max(0, int(fx0)), max(0, int(fy0))
    fx1, fy1 = min(cols, int(math.ceil(fx1))), min(rows, int(math.ceil(fy1)))
    width = max(1, fx1 - fx0)
    hand_masks = [hull_mask(h, (rows, cols)) for h in hands]
    face_mask = np.zeros((rows, cols), bool)
    face_mask[fy0:fy1, fx0:fx1] = True
    covered = np.zeros((rows, cols), bool)
    for m in hand_masks:
        covered |= cv2.dilate(m.astype(np.uint8), np.ones((max(3, width // 10),) * 2, np.uint8)).astype(bool)
    uncovered = face_mask & ~covered & (matte > 0.5)   # DAViD's depth is meant for the person only
    res = {"face_px": width, "face_uncovered": round(float(uncovered.sum() / max(1, face_mask.sum())), 3)}
    r = max(1, width // 25)
    ref = relief = None
    if uncovered.sum() >= 0.2 * face_mask.sum():
        vals = dep[uncovered]
        ref, relief = float(np.median(vals)), float(np.percentile(vals, 95) - np.percentile(vals, 5))
        nose = median_patch(dep, *face["points"][F_NOSE], r)
        res["nose_vs_face"] = None if nose is None else round((nose - ref) / relief, 3)
    mouth = ((face["points"][F_LMOUTH][0] + face["points"][F_RMOUTH][0]) / 2,
             (face["points"][F_ULIP][1] + face["points"][F_LLIP][1]) / 2)
    res["hands"] = []
    for i, (h, m) in enumerate(zip(hands, hand_masks)):
        tip = min(TIPS, key=lambda t: math.hypot(h[t][0] - mouth[0], h[t][1] - mouth[1]))
        sx, sy = h[tip][0] + 0.15 * (h[H_WRIST][0] - h[tip][0]), h[tip][1] + 0.15 * (h[H_WRIST][1] - h[tip][1])
        finger_d, palm_d = median_patch(dep, sx, sy, r), median_patch(dep, *palm_centre(h), r)
        normals = nor[m & (matte > 0.5)]
        mean_n = normals.mean(axis=0) if len(normals) else np.zeros(3)
        entry = {"index": i, "focus": i == focus,
                 "mouth_dist_facewidths": round(math.hypot(h[tip][0] - mouth[0], h[tip][1] - mouth[1]) / width, 2),
                 "matte_on_hand": round(float(np.mean([matte[min(rows - 1, max(0, int(p[1]))), min(cols - 1, max(0, int(p[0])))] for p in h])), 3),
                 "normal_coherence": round(float(np.linalg.norm(mean_n)), 3)}   # 1 = one flat plane
        if ref is not None and finger_d is not None:
            entry["finger_vs_face"] = round((finger_d - ref) / relief, 3)
            entry["palm_vs_face"] = round((palm_d - ref) / relief, 3) if palm_d is not None else None
        res["hands"].append(entry)
    if pill_box is not None:
        x0, y0, x1, y1 = [int(v) for v in pill_box]
        box = (slice(max(0, y0), y1), slice(max(0, x0), x1))
        res["pill_px"] = [x1 - x0, y1 - y0]
        res["pill_matte_mean"] = round(float(matte[box].mean()), 3)
        res["pill_matte_min"] = round(float(matte[box].min()), 3)
        if relief:
            res["pill_vs_palm_depth"] = round((float(np.median(dep[box])) - median_patch(dep, *palm_centre(hands[focus]), r)) / relief, 3)
        # surface-normal "bump": mean angle between the pill box's normals and the palm's median normal, against the
        # same angle on equal boxes elsewhere on the hand (no pill there)
        palm_mask = hull_mask(hands[focus], (rows, cols)) & (matte > 0.5)
        if palm_mask.sum():
            palm_n = np.median(nor[palm_mask], axis=0)
            palm_n /= np.linalg.norm(palm_n) + 1e-8
            angle = lambda b: float(np.degrees(np.arccos(np.clip(b.reshape(-1, 3) @ palm_n, -1, 1))).mean())  # noqa: E731
            res["pill_normal_angle_deg"] = round(angle(nor[box]), 1)
            bw, bh = x1 - x0, y1 - y0
            ys, xs = np.nonzero(palm_mask)
            elsewhere = []
            for qy in np.linspace(ys.min(), max(ys.min(), ys.max() - bh), 4).astype(int):
                for qx in np.linspace(xs.min(), max(xs.min(), xs.max() - bw), 4).astype(int):
                    other = (slice(qy, qy + bh), slice(qx, qx + bw))
                    if palm_mask[other].mean() > 0.9 and not (qx < x1 and qx + bw > x0 and qy < y1 and qy + bh > y0):
                        elsewhere.append(round(angle(nor[other]), 1))
            res["hand_normal_angle_deg_elsewhere"] = elsewhere
    return res


def to_px(face_n, hands_n, w, h, ox=0.0, oy=0.0, s=1.0):
    """Packet coordinates (normalised to the 640 frame) -> pixels of an image cut from it at (ox, oy), scaled by s."""
    x, y, bw, bh = face_n["box"]
    face = {"box": ((x * w - ox) * s, (y * h - oy) * s, ((x + bw) * w - ox) * s, ((y + bh) * h - oy) * s),
            "points": [((p[0] * w - ox) * s, (p[1] * h - oy) * s) for p in face_n["points"]]}
    return face, [[((p[0] * w - ox) * s, (p[1] * h - oy) * s) for p in hand] for hand in hands_n]


def colour(img, cmap=cv2.COLORMAP_INFERNO):
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    return cv2.applyColorMap((np.clip((img - lo) / max(1e-6, hi - lo), 0, 1) * 255).astype(np.uint8), cmap)


def main():
    os.makedirs(OUT, exist_ok=True)
    service = LandmarkService.get_instance()
    if service.depth is None:
        raise SystemExit(f"Depth Anything V2 unavailable: {service.depth_error}")
    sessions = {name: session(path, int(os.environ.get("DAVID_THREADS", "16"))) for name, path in MODELS.items()}
    results = []
    for clip, when, kind, pill in FRAMES:
        native, small, before = frames_at(f"/data/{clip}", when)
        engine = service.new_engine()
        for seq, (rel, im) in enumerate(before, start=1):
            engine.process(im, seq, 1000.0 * rel)
        packet = None
        for extra in range(3):   # depth is read on the frame after one with a hand near a face
            packet = engine.process(small, len(before) + 1 + extra, 1000.0 * (when + extra / 15.0))
        faces, hands = packet["faces"], packet["hands"]
        if not faces or not hands:
            results.append({"clip": clip, "t": when, "kind": kind, "error": f"faces {len(faces)} hands {len(hands)}"})
            print(results[-1])
            continue
        W, H = small.size
        face_n = max(faces, key=lambda f: f["box"][2] * f["box"][3])   # the patient = the largest face
        mouth_n = ((face_n["points"][F_LMOUTH][0] + face_n["points"][F_RMOUTH][0]) / 2,
                   (face_n["points"][F_ULIP][1] + face_n["points"][F_LLIP][1]) / 2)
        if pill is not None:   # the hand holding the pill
            pc = ((pill[0] + pill[2]) / 2 / native.width, (pill[1] + pill[3]) / 2 / native.height)
            focus = min(range(len(hands)), key=lambda i: min(math.hypot(p[0] - pc[0], p[1] - pc[1]) for p in hands[i]))
        else:                  # the hand at the mouth
            focus = min(range(len(hands)), key=lambda i: min(math.hypot(hands[i][t][0] - mouth_n[0], hands[i][t][1] - mouth_n[1]) for t in TIPS))
        disparity = service.depth.disparity(small)
        dav2_entries = dav2.hand_depth(disparity, faces, hands)
        xs = [face_n["box"][0], face_n["box"][0] + face_n["box"][2]] + [p[0] for p in hands[focus]]
        ys = [face_n["box"][1], face_n["box"][1] + face_n["box"][3]] + [p[1] for p in hands[focus]]
        side = min(H, 1.25 * max((max(xs) - min(xs)) * W, (max(ys) - min(ys)) * H))
        cx, cy = (min(xs) + max(xs)) / 2 * W, (min(ys) + max(ys)) / 2 * H
        ox, oy = min(max(0, cx - side / 2), W - side), min(max(0, cy - side / 2), H - side)
        k = native.width / W
        variants = {
            "full640": (np.asarray(small), 0, 0, 1.0),
            "crop640": (np.asarray(small)[int(oy):int(oy + side), int(ox):int(ox + side)], ox, oy, 1.0),
            "cropnat": (np.asarray(native)[int(oy * k):int((oy + side) * k), int(ox * k):int((ox + side) * k)], ox, oy, k),
        }
        entry = {"clip": clip, "t": when, "kind": kind, "faces": len(faces), "hands": len(hands), "focus_hand": hands.index(hands[focus]),
                 "dav2_front": [None if e is None else e["front"] for e in dav2_entries], "variants": {}}
        panels = []
        for name, (rgb, vx, vy, s) in variants.items():
            rgb = np.ascontiguousarray(rgb)
            maps, times = run_david(sessions, rgb)
            face, hpx = to_px(face_n, hands, W, H, vx, vy, s)
            pill_px = None if pill is None else tuple(((pill[i] / k) - (vx if i % 2 == 0 else vy)) * s for i in range(4))
            m = measure(maps, face, hpx, focus, pill_px, rgb.shape[:2])
            m["seconds"], m["input_px"] = times, list(rgb.shape[:2])
            if name == "full640":   # sign check: DAViD depth against DA-V2 disparity (nearer = larger) on the person
                d2 = cv2.resize(disparity, (W, H))
                person = maps["matte"] > 0.5
                a, b = maps["depth"][person], d2[person]
                rank = lambda v: np.argsort(np.argsort(v)).astype(np.float64)  # noqa: E731
                m["corr_dav2"] = round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 3)
            entry["variants"][name] = m
            if name != "full640":
                vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
                for hand in hpx:
                    for p in hand:
                        cv2.circle(vis, (int(p[0]), int(p[1])), max(2, rgb.shape[1] // 160), (255, 0, 0), -1)
                if pill_px is not None:
                    cv2.rectangle(vis, (int(pill_px[0]), int(pill_px[1])), (int(pill_px[2]), int(pill_px[3])), (0, 255, 255), 2)
                person = maps["matte"] > 0.5
                tiles = [vis, cv2.applyColorMap((maps["matte"] * 255).astype(np.uint8), cv2.COLORMAP_BONE),
                         np.where(person[..., None], colour(maps["depth"] if not person.any() else np.where(person, maps["depth"], np.percentile(maps["depth"][person], 2))), 0).astype(np.uint8),
                         ((maps["normal"] + 1) / 2 * 255).astype(np.uint8)[..., ::-1]]
                tiles.append(colour(cv2.resize(disparity, (W, H))[int(oy):int(oy + side), int(ox):int(ox + side)])
                             if name == "crop640" else np.zeros_like(vis))
                row = np.hstack([cv2.resize(t, (320, 320)) for t in tiles])
                cv2.putText(row, f"{clip} {when}s {kind} [{name}]", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                panels.append(row)
        header = np.zeros((22, panels[0].shape[1], 3), np.uint8)
        for i, label in enumerate(["frame + hand landmarks", "DAViD matte (white = person)", "DAViD depth (bright = nearer)",
                                   "DAViD surface normals", "DA-V2 disparity (bright = nearer)"]):
            cv2.putText(header, label, (6 + 320 * i, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f"{OUT}/{os.path.basename(clip)[:-4]}_{when}.jpg", np.vstack([header] + panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
        results.append(entry)
        print(json.dumps({"clip": clip, "t": when, "dav2_front_focus": entry["dav2_front"][focus],
                          "cropnat_focus": entry["variants"]["cropnat"]["hands"][focus], "corr_dav2": entry["variants"]["full640"].get("corr_dav2")}))

    # CPU cost on one 512x512 input, median of 5 after a warm-up: at the server's 4 threads and at 16; and Depth
    # Anything V2 Small as the server runs it (266 px long side, 4 threads)
    timing = {}
    tensor = np.random.default_rng(0).random((1, 3, ROI, ROI), dtype=np.float32)
    for threads in (4, 16):
        for name, path in MODELS.items():
            sess = session(path, threads)
            sess.run(None, {"input": tensor})
            runs = []
            for _ in range(5):
                start = time.perf_counter()
                sess.run(None, {"input": tensor})
                runs.append(time.perf_counter() - start)
            timing[f"david_base_{name}_{threads}_threads_s"] = round(float(np.median(runs)), 3)
    image = Image.fromarray((np.random.default_rng(1).random((360, 640, 3)) * 255).astype(np.uint8))
    service.depth.disparity(image)
    runs = []
    for _ in range(5):
        start = time.perf_counter()
        service.depth.disparity(image)
        runs.append(time.perf_counter() - start)
    timing["dav2_small_server_setting_s"] = round(float(np.median(runs)), 3)
    print("TIMING", json.dumps(timing))
    with open(f"{OUT}/probe.json", "w") as f:
        json.dump({"frames": results, "timing": timing}, f, indent=1)
    print("wrote", f"{OUT}/probe.json")


if __name__ == "__main__":
    main()
