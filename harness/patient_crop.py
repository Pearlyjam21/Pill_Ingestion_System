"""Where the patient is in each clip, as a fixed crop window: the 'digital zoom' a patient-centred preprocessing step
would apply before the landmark models.

Causal and per clip: only the first WINDOW_S seconds are looked at (the reminder has started, the gesture has not),
at SAMPLE_FPS, with the server's own landmark engine on the 640 px frame. The largest face is the patient, as in
run_intake_eval.py (the live system recognises the enrolled face). The window is

  face found in >= MIN_SAMPLES frames:  FACE_WIDTHS face widths wide around the face centre (median box), top
                                         TOP_FACE face heights above the face, the frame's own aspect ratio
  else a person found (YOLOX-S, COCO     the person in front of the camera: per frame the person box with the
  "person", in >= MIN_SAMPLES frames):   largest area x centrality (1 - |centre x - 0.5|), median over frames;
                                         PERSON_WIDTHS of its width wide, its top at the person's top
  else:                                  the whole frame (no crop)

(A first version fell back on the widest pose instead of a person detector: on the contact sheet it zoomed onto a
person in the background in 2 of 3 clips, so the patient-finder matters as much as the crop.)

clamped to at most MAX_ZOOM times zoom and shifted inside the frame. A window as wide as the frame is no crop.
Each lighting copy gets its own window from its own frames (a dark copy may find no face).

Usage (inside the medcareai2-app image):
  python -I -B /work/harness/patient_crop.py --data /data --out /work/results/patient_boxes.json --workers 8
Writes the boxes (normalised x0, y0, x1, y1) and a contact sheet of the crops next to the JSON.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/src")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ["DEPTH_MODEL_PATH"] = "/nonexistent/depth.onnx"
os.environ["OBJECT_MODEL_PATH"] = "/nonexistent/objects.onnx"

WINDOW_S = 4.0
SAMPLE_FPS = 5.0
MIN_SAMPLES = 3
FACE_WIDTHS = 6.0       # the face, a hand at the mouth, a hand holding a pill at the chest, and room to move
TOP_FACE = 0.4
PERSON_WIDTHS = 1.3     # a seated person's box is about their shoulder width: their head, chest and hands
PERSON_SCORE = 0.4
OBJECT_MODEL = "/work/models/objects/yolox_s.onnx"
MAX_ZOOM = 3.0
WIDTH = 640


def person_boxes(detector, image):
    """COCO 'person' boxes (x0, y0, x1, y1 in pixels) from the server's YOLOX-S, whose own detect() keeps only the
    objects watched near a mouth."""
    import numpy as np

    from app.services.landmarks import objects

    tensor, ratio = objects.preprocess(np.asarray(image)[:, :, ::-1], detector.size)
    raw = detector.session.run(None, {detector.input_name: tensor})[0]
    predictions = objects.decode(raw[0], detector._grid, detector._stride)
    scores = predictions[:, 4] * predictions[:, 5]          # objectness x P(person): COCO class 0
    keep = scores >= PERSON_SCORE
    if not keep.any():
        return []
    boxes, scores = predictions[keep, :4], scores[keep]
    corners = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                        boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], axis=1) / ratio
    return [tuple(float(v) for v in corners[i]) for i in objects.nms(corners, scores)]


def median(values):
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def window(cx, top, cw, W, H):
    """A window cw px wide (the frame's aspect) centred on cx with its top at `top`, inside the frame, in normalised
    coordinates; None when it would be the whole frame."""
    cw = max(cw, W / MAX_ZOOM)
    if cw >= W:
        return None
    ch = cw * H / W
    x0 = min(max(0.0, cx - cw / 2), W - cw)
    y0 = min(max(0.0, top), H - ch)
    return [round(x0 / W, 4), round(y0 / H, 4), round((x0 + cw) / W, 4), round((y0 + ch) / H, 4)]


def patient_box(path: str, rel: str) -> dict:
    import av
    from PIL import Image

    from app.services.landmark_service import LandmarkService

    engine = LandmarkService.get_instance().new_engine()
    container = av.open(path)
    faces, images = [], []
    t0, next_t, seq, W, H = None, 0.0, 0, None, None
    for frame in container.decode(container.streams.video[0]):
        if frame.time is None:
            continue
        t0 = frame.time if t0 is None else t0
        rel_t = frame.time - t0
        if rel_t > WINDOW_S:
            break
        if rel_t + 1e-6 < next_t:
            continue
        next_t += 1.0 / SAMPLE_FPS
        img = frame.to_image()
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.Resampling.BILINEAR)
        W, H = img.size
        seq += 1
        packet = engine.process(img, seq, (1000.0 + rel_t) * 1000.0)
        if packet["faces"]:
            x, y, w, h = max(packet["faces"], key=lambda f: f["box"][2] * f["box"][3])["box"]
            faces.append((x * W, y * H, w * W, h * H))
        images.append(img)
    container.close()
    out = {"video": rel, "frame": [W, H], "samples": seq, "face_samples": len(faces)}
    if len(faces) >= MIN_SAMPLES:
        x, y, w, h = (median([f[i] for f in faces]) for i in range(4))
        out.update(source="face", face_width_px=round(w, 1),
                   box=window(x + w / 2, y - TOP_FACE * h, FACE_WIDTHS * w, W, H))
    else:
        from app.services.landmarks.objects import ObjectDetector

        detector = ObjectDetector(OBJECT_MODEL, threads=2)
        people = []
        for img in images:
            boxes = person_boxes(detector, img)
            if boxes:   # the person in front of the camera: big and central
                people.append(max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
                                  * (1.0 - abs((b[0] + b[2]) / 2 / W - 0.5))))
        out["person_samples"] = len(people)
        if len(people) >= MIN_SAMPLES:
            x0, y0, x1, y1 = (median([p[i] for p in people]) for i in range(4))
            out.update(source="person", person_width_px=round(x1 - x0, 1),
                       box=window((x0 + x1) / 2, y0, PERSON_WIDTHS * (x1 - x0), W, H))
        else:
            out.update(source="none", box=None)
    if out["box"] is None:
        out["zoom"] = 1.0
    else:
        out["zoom"] = round(1.0 / (out["box"][2] - out["box"][0]), 2)
    return out


def contact_sheet(data: Path, boxes: dict, out_path: Path):
    import av
    import cv2
    import numpy as np

    tiles = []
    for rel, entry in sorted(boxes.items()):
        if rel.startswith("lighting/"):
            continue
        container = av.open(str(data / rel))
        img = None
        for frame in container.decode(container.streams.video[0]):
            img = frame.to_ndarray(format="bgr24")
            break
        container.close()
        img = cv2.resize(img, (320, round(img.shape[0] * 320 / img.shape[1])))
        h, w = img.shape[:2]
        if entry["box"]:
            x0, y0, x1, y1 = entry["box"]
            cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 255, 255), 2)
        cv2.putText(img, f"{Path(rel).stem} {entry['source']} x{entry['zoom']}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(img, 0, 180 - h, 0, 0, cv2.BORDER_CONSTANT) if h < 180 else img[:180])
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    data = Path(args.data)
    videos = sorted(data.rglob("*.mp4"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(patient_box, [str(p) for p in videos],
                                [str(p.relative_to(data)).replace("\\", "/") for p in videos]))
    boxes = {r["video"]: r for r in results}
    Path(args.out).write_text(json.dumps(boxes, indent=1))
    for r in results:
        print(f"{r['video']:<34} {r['source']:<5} faces {r['face_samples']:>2}/{r['samples']:<2} zoom x{r['zoom']} box {r['box']}")
    contact_sheet(data, boxes, Path(args.out).with_suffix(".jpg"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
