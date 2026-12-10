"""The live pipeline's verdict on every clip and the CPU it took, to compare two live-server settings, e.g. the
people-at-the-back filter (LIVE_FOCUS=1, the default) against following everyone (LIVE_FOCUS=0). The depth and
object models are off here (their results arrive at wall-clock times, which would differ between runs), so a
difference comes from the landmarks alone.

  docker run --rm -e LIVE_FOCUS=0 -v C:/medcareai/MedAiCarePlus:/src:ro -v C:/pilldetector:/work \
    -v C:/Users/Pearl/Downloads/pillintakeai:/data:ro -w /work/harness --entrypoint python medcareai2-app \
    -I -B live_verdicts.py focus0 "/data/real/*.mp4" "/data/*.mp4"
"""
import asyncio
import csv
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LIVE_EVENT_DIR", "/tmp/live_events")
import live_server as ls  # noqa: E402

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from app.services.landmarks import engine as eng  # noqa: E402


async def run(tag, clips):
    ls.Background.submit = lambda self, *job: None
    runs = {"face": 0, "hand": 0, "pose": 0}
    names = {id(spec): name for name, spec in eng.SPECS.items()}
    landmarks = eng.Tracker.landmarks

    def counted(self, image, roi):
        runs[names[id(self.spec)]] += 1
        return landmarks(self, image, roi)

    eng.Tracker.landmarks = counted
    live = ls.Live()
    rows, frames_total, cpu_total, wall_total = [], 0, 0.0, 0.0
    for clip in clips:
        live.reset()
        capture = cv2.VideoCapture(clip)
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        before = dict(runs)
        cpu, wall, seq = time.process_time(), time.perf_counter(), 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            image = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (ls.W, ls.H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            await live.step(image, seq / fps, want_grid=False)
            seq += 1
        cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
        frames_total, cpu_total, wall_total = frames_total + seq, cpu_total + cpu, wall_total + wall
        name = os.path.basename(clip)
        rows.append({"clip": name, "label": "took" if name.startswith(("t_", "1_")) else "not",
                     "verdict": live.latest["verdict"], "events": live.events, "frames": seq,
                     "cpu_ms_per_frame": round(1000 * cpu / max(1, seq), 1), "fps": round(seq / wall, 1),
                     **{f"{k}_runs_per_frame": round((runs[k] - before[k]) / max(1, seq), 2) for k in runs}})
        print(rows[-1], flush=True)
    out = f"/work/results/live_verdicts_{tag}.csv"
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{tag}: {len(rows)} clips, {frames_total} frames, CPU {1000 * cpu_total / frames_total:.1f} ms a frame, "
          f"{frames_total / wall_total:.1f} fps; landmark runs a frame: "
          + ", ".join(f"{k} {v / frames_total:.2f}" for k, v in runs.items()) + f"; table {out}")


if __name__ == "__main__":
    clips = sorted({c for pattern in sys.argv[2:] for c in glob.glob(pattern)})
    asyncio.run(run(sys.argv[1], clips))
