"""Where the live server's time goes, on a recorded clip: per stage and per tracker, frame after frame as fast as the
pipeline allows (as in a live session, where the client always has a newer camera frame waiting).

  docker run --rm -v C:/medcareai/MedAiCarePlus:/src:ro -v C:/pilldetector:/work \
    -v C:/Users/Pearl/Downloads/pillintakeai:/data:ro -w /work/harness --entrypoint python medcareai2-app \
    -I -B live_profile.py /data/real/t_g4.mp4 [--no-background] [--no-grid] [--no-spin]
"""
import argparse
import asyncio
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_server as ls  # noqa: E402  (sets the model paths and the cadence before the app modules load)

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from app.services.landmarks import engine as eng  # noqa: E402


def no_spin():
    """Every ONNX Runtime session made from here on lets its idle threads sleep instead of spin-waiting."""
    import onnxruntime as ort

    original = ort.SessionOptions

    def options():
        made = original()
        made.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return made

    ort.SessionOptions = options


def summary(name, values):
    if not values:
        return f"{name:<22} -"
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    return f"{name:<22} mean {statistics.mean(values) * 1000:6.1f} ms   median {statistics.median(values) * 1000:6.1f}   p90 {p90 * 1000:6.1f}"


async def run(args):
    if args.no_spin:
        no_spin()
    if args.no_background:
        ls.Background.submit = lambda self, *job: None
    names = {id(spec): name for name, spec in eng.SPECS.items()}
    per_tracker = {name: [] for name in eng.SPECS}
    original_step = eng.Tracker.step

    def timed_step(self, image):
        started = time.perf_counter()
        found = original_step(self, image)
        per_tracker[names[id(self.spec)]].append(time.perf_counter() - started)
        return found

    eng.Tracker.step = timed_step
    original_process = eng.VisionEngine.process
    engine_times, counts = [], []

    def timed_process(self, image, seq, timestamp):
        started = time.perf_counter()
        packet = original_process(self, image, seq, timestamp)
        engine_times.append(time.perf_counter() - started)
        counts.append((len(packet["faces"]), len(packet["hands"]), len(packet["poses"])))
        return packet

    eng.VisionEngine.process = timed_process

    live = ls.Live()
    if args.threads:
        # The landmark models again, on this many ONNX Runtime threads each (the live server loads them on 1).
        live.service.models = eng.load_models(os.environ["LANDMARK_MODEL_DIR"], threads=args.threads)
        live.reset()
    capture = cv2.VideoCapture(args.clip)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(args.start * fps))
    inference, render, frames = [], [], 0
    started, cpu = time.perf_counter(), time.process_time()
    while args.frames <= 0 or frames < args.frames:
        ok, bgr = capture.read()
        if not ok:
            break
        image = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (ls.W, ls.H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        step_started = time.perf_counter()
        grid, spent, _ = await live.step(image, frames / fps, want_grid=not args.no_grid)
        total = time.perf_counter() - step_started
        if grid is not None:
            cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
            total = time.perf_counter() - step_started
        inference.append(spent)
        render.append(total - spent)
        frames += 1
    wall, cpu = time.perf_counter() - started, time.process_time() - cpu
    skip = min(10, frames // 4)          # the first frames include ONNX Runtime's warm-up
    faces, hands, poses = zip(*counts[skip:]) if counts[skip:] else ((0,), (0,), (0,))
    print(f"{os.path.basename(args.clip)} from {args.start:.1f} s, {frames} frames in {wall:.1f} s = {frames / wall:.1f} fps "
          f"(background {'off' if args.no_background else 'on'}, grid {'off' if args.no_grid else 'on'}, "
          f"spinning {'off' if args.no_spin else 'on'}, landmark threads {args.threads or 1}); "
          f"CPU {1000 * cpu / max(1, frames):.0f} ms a frame ({cpu / wall:.1f} cores busy); mean in view: {statistics.mean(faces):.1f} faces, "
          f"{statistics.mean(hands):.1f} hands, {statistics.mean(poses):.1f} bodies")
    print(summary("inference (step)", inference[skip:]))
    print(summary("  landmark engine", engine_times[skip:]))
    for name, values in per_tracker.items():
        print(summary(f"    {name} tracker", values[skip:]))
    print(summary("render + encode", render[skip:]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip")
    parser.add_argument("--start", type=float, default=0.0, help="seconds into the clip")
    parser.add_argument("--frames", type=int, default=0, help="at most this many frames (0 = to the end)")
    parser.add_argument("--no-background", action="store_true", help="depth and objects never run")
    parser.add_argument("--no-grid", action="store_true", help="skip the six panels")
    parser.add_argument("--no-spin", action="store_true", help="ONNX Runtime threads sleep when idle")
    parser.add_argument("--threads", type=int, default=0, help="reload the landmark models on this many threads (the live server uses 1)")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
