"""How often the landmark engine finds a face (and a hand) per clip, with and without an exposure correction of the
frame, to choose one before it goes into the engine. Runs the server's own VisionEngine from /src.

Corrections:
  none      the frame as it is
  gamma     a power curve that brings the frame's mean luma to TARGET when it is outside [LOW, HIGH]
  stretch   PIL autocontrast (1 % cut at each end) when the mean luma is outside [LOW, HIGH]

Usage (inside the app image):
  python -I -B exposure_probe.py --data /data --out /work/results/exposure_probe.json --workers 6 [--only canva]
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/src")
LOW, HIGH, TARGET = 0.30, 0.62, 0.45


def mean_luma(img) -> float:
    from PIL import ImageStat

    return ImageStat.Stat(img.convert("L").resize((64, 36))).mean[0] / 255.0


def correct(img, how: str):
    from PIL import ImageOps

    if how == "none":
        return img
    mean = mean_luma(img)
    if LOW <= mean <= HIGH:
        return img
    if how == "gamma":
        gamma = min(2.5, max(0.35, math.log(TARGET) / math.log(min(max(mean, 0.02), 0.98))))
        lut = [round(255 * (i / 255) ** gamma) for i in range(256)]
        return img.point(lut * 3)
    if how == "stretch":
        return ImageOps.autocontrast(img, cutoff=1)
    raise ValueError(how)


def probe(path: str, rel: str, fps: float, width: int) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    import av
    from PIL import Image

    from app.services.landmarks.engine import VisionEngine, load_models

    models = load_models(Path("/src/models/landmarks"))
    out = {"video": rel}
    for how in ("none", "gamma", "stretch"):
        engine = VisionEngine(models, ThreadPoolExecutor(3))
        container = av.open(path)
        frames = faces = hands = 0
        lumas = []
        t0, next_t = None, 0.0
        for frame in container.decode(video=0):
            if frame.time is None:
                continue
            t = float(frame.time)
            t0 = t if t0 is None else t0
            if t - t0 + 1e-6 < next_t:
                continue
            next_t += 1.0 / fps
            img = frame.to_image()
            if width and img.width > width:
                img = img.resize((width, round(img.height * width / img.width)), Image.Resampling.BILINEAR)
            lumas.append(mean_luma(img))
            packet = engine.process(correct(img, how), frames, 1000.0 + frames)
            frames += 1
            faces += bool(packet["faces"])
            hands += bool(packet["hands"])
        container.close()
        out[how] = {"frames": frames, "face_pct": round(100 * faces / max(frames, 1), 1),
                    "hand_pct": round(100 * hands / max(frames, 1), 1)}
        out["mean_luma"] = round(sum(lumas) / max(len(lumas), 1), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    data = Path(args.data)
    videos = sorted(p for p in data.rglob("*.mp4") if args.only in str(p))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(probe, [str(p) for p in videos],
                                [str(p.relative_to(data)).replace("\\", "/") for p in videos],
                                [15.0] * len(videos), [640] * len(videos)))
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"{'clip':<34}{'luma':>6}  face% none/gamma/stretch   hand% none/gamma/stretch")
    for r in results:
        print(f"{r['video']:<34}{r['mean_luma']:>6}  "
              + "/".join(f"{r[h]['face_pct']:>5}" for h in ("none", "gamma", "stretch")) + "   "
              + "/".join(f"{r[h]['hand_pct']:>5}" for h in ("none", "gamma", "stretch")))


if __name__ == "__main__":
    main()
