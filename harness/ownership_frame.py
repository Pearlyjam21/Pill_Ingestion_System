"""Render the ownership geometry of one frame: face boxes, every pose's nose, shoulders and wrists (one colour per
pose, with the wrist visibility), and every hand's points with its index, so the hand-to-body rule can be judged
by eye.

Usage (inside the medcareai2-app image, /src = MedAiCarePlus, /data = the clips):
  python -I -B ownership_frame.py /data/real/t_g1.mp4 2.9 /work/results/frames/own_t_g1.jpg
"""
import os
import sys

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/nonexistent/depth.onnx")
os.environ.setdefault("OBJECT_MODEL_PATH", "/nonexistent/objects.onnx")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from depth_frame import frame_at  # noqa: E402
from app.services.landmark_service import LandmarkService  # noqa: E402

COLOURS = [(0, 200, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0), (128, 128, 255)]


def main(path, when, out, warmup="12"):
    engine = LandmarkService.get_instance().new_engine()
    # Warm the trackers up on the frames before `when`, so the poses/hands are the tracked ones, as in the harness.
    start = max(0.0, float(when) - int(warmup) / 15)
    packet = None
    for index in range(int(warmup) + 1):
        image = frame_at(path, start + index / 15)
        packet = engine.process(image, index + 1, 1000.0 + index * 66.7)
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    w, h = image.width, image.height
    for face in packet["faces"]:
        x, y, bw, bh = face["box"]
        cv2.rectangle(frame, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (255, 255, 255), 1)
    for index, pose in enumerate(packet["poses"]):
        colour = COLOURS[index % len(COLOURS)]
        nose = (int(pose["nose"][0] * w), int(pose["nose"][1] * h))
        cv2.circle(frame, nose, 5, colour, -1)
        cv2.putText(frame, f"P{index}", (nose[0] + 6, nose[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        shoulders = [(int(p[0] * w), int(p[1] * h)) for p in pose["shoulders"]]
        cv2.line(frame, shoulders[0], shoulders[1], colour, 2)
        for wrist in pose["wrists"]:
            point = (int(wrist[0] * w), int(wrist[1] * h))
            cv2.drawMarker(frame, point, colour, cv2.MARKER_CROSS, 16, 2)
            cv2.putText(frame, f"P{index}w{wrist[2]:.2f}", (point[0] + 6, point[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, colour, 1, cv2.LINE_AA)
    for index, hand in enumerate(packet["hands"]):
        for point in hand:
            cv2.circle(frame, (int(point[0] * w), int(point[1] * h)), 2, (0, 0, 255), -1)
        root = (int(hand[0][0] * w), int(hand[0][1] * h))
        cv2.circle(frame, root, 6, (0, 0, 255), 2)
        cv2.putText(frame, f"H{index}", (root[0] + 8, root[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{os.path.basename(path)} @ {float(when):.2f}s  red: hands (circle = wrist)  colours: poses, x = wrists",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, frame)
    print("poses", [(p["nose"], [round(v, 2) for wr in p["wrists"] for v in wr]) for p in packet["poses"]])
    print("hands", [[round(v, 2) for v in hand[0]] for hand in packet["hands"]])
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
