"""Render what the depth model read on one frame: the frame and its depth map side by side, with the face box,
the mouth point, the three fingertips and the finger sample point, and the hand_depth entries printed.

Usage (inside the medcareai2-app image, /src = MedAiCarePlus, /data = the clips):
  DEPTH_INPUT_SIZE=364 python -I -B depth_frame.py /data/real/f_w1.mp4 10.2 /work/results/frames/depth_f_w1.jpg
"""
import os
import sys

sys.path.insert(0, "/src")
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/src/models/depth/depth_anything_v2_small.onnx")
os.environ.setdefault("DEPTH_EVERY", "1")

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from app.services.landmark_service import LandmarkService  # noqa: E402
from app.services.landmarks import depth  # noqa: E402


def frame_at(path, when, width=640):
    container = av.open(path)
    stream = container.streams.video[0]
    t0 = None
    for frame in container.decode(stream):
        if frame.time is None:
            continue
        t0 = frame.time if t0 is None else t0
        if frame.time - t0 >= when:
            image = frame.to_image()
            container.close()
            return image.resize((width, round(image.height * width / image.width)), Image.Resampling.BILINEAR)
    raise SystemExit(f"{path}: no frame at {when} s")


def main(path, when, out):
    service = LandmarkService.get_instance()
    if service.depth is None:
        raise SystemExit(f"depth model unavailable: {service.depth_error}")
    image = frame_at(path, float(when))
    engine = service.new_engine()
    packet = None
    for seq in range(1, 4):            # the engine reads depth on the frame after one with a hand near a face
        packet = engine.process(image, seq, 1000.0 * seq)
    disparity = service.depth.disparity(image)
    rows, cols = disparity.shape
    entries = packet.get("hand_depth") or depth.hand_depth(disparity, packet["faces"], packet["hands"])
    print("faces", len(packet["faces"]), "hands", len(packet["hands"]), "map", disparity.shape)
    for index, entry in enumerate(entries):
        print(f"hand {index}: {entry}")

    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    scaled = cv2.resize(disparity, (image.width, image.height))
    normalised = ((scaled - scaled.min()) / max(1e-6, scaled.max() - scaled.min()) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(normalised, cv2.COLORMAP_INFERNO)
    w, h = image.width, image.height
    for canvas in (frame, heat):
        for face in packet["faces"]:
            x, y, bw, bh = face["box"]
            cv2.rectangle(canvas, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (255, 255, 255), 1)
            points = face["points"]
            mouth = (int((points[5][0] + points[8][0]) / 2 * w), int((points[2][1] + points[3][1]) / 2 * h))
            cv2.circle(canvas, mouth, 4, (0, 255, 0), -1)
        for hand, entry in zip(packet["hands"], entries):
            for tip in depth.TIPS:
                cv2.circle(canvas, (int(hand[tip][0] * w), int(hand[tip][1] * h)), 3, (255, 0, 0), -1)
            if entry:
                face = packet["faces"][entry["face"]]
                points = face["points"]
                mouth = ((points[5][0] + points[8][0]) / 2, (points[2][1] + points[3][1]) / 2)
                tip = min(depth.TIPS, key=lambda t: (hand[t][0] - mouth[0]) ** 2 + (hand[t][1] - mouth[1]) ** 2)
                sx = hand[tip][0] + depth.TIP_INSET * (hand[0][0] - hand[tip][0])
                sy = hand[tip][1] + depth.TIP_INSET * (hand[0][1] - hand[tip][1])
                cv2.circle(canvas, (int(sx * w), int(sy * h)), 5, (0, 0, 255), 2)
                cv2.putText(canvas, f"front {entry['front']:+.2f}", (int(sx * w) + 8, int(sy * h) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    label = f"{os.path.basename(path)} @ {float(when):.2f}s  green: mouth  blue: tips  red: finger sample"
    cv2.putText(frame, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, np.hstack([frame, heat]))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
