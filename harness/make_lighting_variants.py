"""Make dark (under-exposed) and high-exposure (over-exposed) copies of every clip in the dataset.

The exposure change is done the way a camera does it: each frame is decoded, converted from sRGB to linear light,
multiplied by 2**EV, and encoded back to sRGB.

  dark   EV -3 (1/8 of the light), plus sensor noise added in linear light: shot noise (grows with the signal)
         and a read-noise floor, fresh on every frame. A face at sRGB 150 lands near 55, a dim background near 18.
  bright EV +1.5 (2.8x the light), each channel clipped at full scale, so bright skin and windows burn out to white
         and lose their texture, as an over-exposed phone video does.

Only the lighting changes: resolution, every frame's timestamp and the file name stay the same (libx264, CRF 18), so a
clip keeps its t_/f_ label and the harness reads the copies with the originals.

Usage (inside the medcareai2-app image, which has PyAV with libx264 and numpy):
  MSYS_NO_PATHCONV=1 docker run --rm -v "C:/Users/Pearl/Downloads/pillintakeai:/data" -v "C:/pilldetector:/work"     --entrypoint python medcareai2-app -I -B /work/harness/make_lighting_variants.py --data /data --workers 6
Output: <data>/lighting/dark/<relative path>, <data>/lighting/bright/<relative path>.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import numpy as np

VARIANTS = {"dark": -3.0, "bright": 1.5}
SHOT = 0.0005      # linear-light shot-noise variance per unit signal (dark only)
READ = 0.002       # linear-light read-noise sigma (dark only)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)


LIN = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)
# Encoding table: linear value quantised to 1/65535 steps, then to 8-bit sRGB.
ENC = (linear_to_srgb(np.arange(65536, dtype=np.float32) / 65535.0) * 255.0 + 0.5).astype(np.uint8)


def transform(frame_rgb: np.ndarray, ev: float, rng: np.random.Generator) -> np.ndarray:
    gain = 2.0 ** ev
    if ev >= 0:
        # Without noise the whole map is a per-value lookup table.
        lut = ENC[np.clip(LIN * gain * 65535.0, 0, 65535).astype(np.int64)]
        return lut[frame_rgb]
    lin = LIN[frame_rgb] * gain
    sigma = np.sqrt(SHOT * lin + READ * READ)
    lin = lin + sigma * rng.standard_normal(lin.shape, dtype=np.float32)
    return ENC[np.clip(lin * 65535.0, 0, 65535).astype(np.int64)]


def make(src: Path, dst: Path, ev: float, seed: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    rng = np.random.default_rng(seed)
    inp = av.open(str(src))
    ist = inp.streams.video[0]
    out = av.open(str(tmp), "w")
    ost = out.add_stream("libx264", rate=ist.average_rate)
    ost.width, ost.height, ost.pix_fmt = ist.codec_context.width, ist.codec_context.height, "yuv420p"
    # Keep every frame's own timestamp (the phone clips are variable-rate).
    ost.time_base = ost.codec_context.time_base = ist.time_base
    ost.options = {"crf": "18", "preset": "veryfast"}
    n = 0
    for frame in inp.decode(ist):
        if frame.pts is None:
            continue
        nf = av.VideoFrame.from_ndarray(transform(frame.to_ndarray(format="rgb24"), ev, rng), format="rgb24")
        nf.pts, nf.time_base = frame.pts, ist.time_base
        for pkt in ost.encode(nf):
            out.mux(pkt)
        n += 1
    for pkt in ost.encode():
        out.mux(pkt)
    out.close()
    inp.close()
    if n == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"no frames in {src}")
    tmp.replace(dst)
    return f"{dst} {n} frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    data = Path(args.data)
    clips = sorted(p for p in data.rglob("*.mp4") if "lighting" not in p.relative_to(data).parts and not p.name.endswith(".part.mp4"))
    jobs = []
    for i, src in enumerate(clips):
        rel = src.relative_to(data)
        for k, (name, ev) in enumerate(VARIANTS.items()):
            dst = data / "lighting" / name / rel
            if dst.exists() and not args.force:
                continue
            jobs.append((src, dst, ev, 1000 * i + k))
    print(f"{len(clips)} source clips, {len(jobs)} copies to make", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(make, s, d, ev, seed) for s, d, ev, seed in jobs]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
