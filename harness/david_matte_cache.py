"""DAViD soft mattes for every frame the eval sees, computed once on the GPU and stored per clip, so the mask
experiments (preprocess_eval.py --matte-cache) need no 1.8 s of CPU per frame.

Frames are decoded exactly as run_intake_eval.run_video samples them (15 fps; frame.to_image(); then resized to 640
px wide as preprocess_eval.py does), numbered from 1 in the same way, and the matte is computed as
preprocess_eval.david_matte computes it, only on the CUDA execution provider (GPU and CPU mattes differ by at most
0.0035: scratchpad gpu benchmark, 17 Nov 2026). Stored as uint8 (alpha x 255) in <out>/<clip path with / -> __>.npz.

Usage, in a throwaway GPU container from the app image with onnxruntime-gpu installed (the app image itself is CPU
only; the eval that reads the cache runs in the unchanged image):
  docker run --rm --gpus all -v .../MedAiCarePlus-pillintake:/src:ro -v .../pillintakeai:/data:ro -v C:/pilldetector:/work
    --entrypoint sh medcareai2-app -c 'pip uninstall -y onnxruntime && pip install "onnxruntime-gpu[cuda,cudnn]" &&
    python -B /work/harness/david_matte_cache.py --data /data --out /work/results/david_mattes'
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/work/harness")


def frames(path, fps=15.0, width=640):
    import av
    from PIL import Image

    container = av.open(path)
    t0, next_t, seq = None, 0.0, 0
    for frame in container.decode(container.streams.video[0]):
        if frame.time is None:
            continue
        t = float(frame.time)
        t0 = t if t0 is None else t0
        rel_t = t - t0
        if rel_t + 1e-6 < next_t:
            continue
        next_t += 1.0 / fps
        img = frame.to_image()
        seq += 1
        if img.width != width:
            img = img.resize((width, round(img.height * width / img.width)), Image.Resampling.BILINEAR)
        yield seq, img
    container.close()


def main():
    import onnxruntime as ort

    import preprocess_eval as pe

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--normal-only", action="store_true")
    args = ap.parse_args()
    try:
        ort.preload_dlls()
    except Exception:
        pass
    session = ort.InferenceSession(pe.MATTE_MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit(f"no GPU: {session.get_providers()}")
    pe._SESSION["matte"] = session          # david_matte uses it instead of making a CPU session
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(data.rglob("*.mp4"))
    if args.only:
        videos = [p for p in videos if args.only in str(p)]
    if args.normal_only:
        videos = [p for p in videos if "lighting" not in p.relative_to(data).parts]
    for p in videos:
        rel = str(p.relative_to(data)).replace("\\", "/")
        target = out / f"{rel.replace('/', '__')}.npz"
        if target.exists():
            continue
        start = time.time()
        seqs, mattes = [], []
        for seq, img in frames(str(p)):
            seqs.append(seq)
            mattes.append(np.round(pe.david_matte(np.asarray(img), 1) * 255).astype(np.uint8))
        np.savez_compressed(target, seqs=np.array(seqs), mattes=np.stack(mattes))
        print(f"{rel:<34} frames {len(seqs):>4}  {time.time() - start:5.1f} s", flush=True)


if __name__ == "__main__":
    main()
