"""Render what the object detector saw on one frame: the WATCHED objects' boxes and scores, the hands' points
and which hand holds what (hand_objects), as the engine computes them.

Usage (inside the medcareai2-app image, /src = MedAiCarePlus, /data = the clips):
  python -I -B objects_frame.py /data/real/f_w1.mp4 9.8 /work/results/frames/objects_f_w1.jpg
"""
import os
import sys

sys.path.insert(0, "/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # depth_frame, under python -I
os.environ.setdefault("LANDMARK_MODEL_DIR", "/src/models/landmarks")
os.environ.setdefault("DEPTH_MODEL_PATH", "/nonexistent/depth.onnx")
os.environ.setdefault("OBJECT_MODEL_PATH", "/work/models/objects/yolox_s.onnx")
os.environ.setdefault("OBJECT_EVERY", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from depth_frame import frame_at  # noqa: E402
from app.services.landmark_service import LandmarkService  # noqa: E402
from app.services.landmarks import objects  # noqa: E402


def main(path, when, out):
    service = LandmarkService.get_instance()
    if service.objects is None:
        raise SystemExit(f"object model unavailable: {service.objects_error}")
    image = frame_at(path, float(when))
    engine = service.new_engine()
    packet = None
    for seq in range(1, 4):            # the engine detects on the frame after one with a hand near a face
        packet = engine.process(image, seq, 1000.0 * seq)
    found = packet.get("objects")
    if found is None:
        found = service.objects.detect(image)
        packet["hand_objects"] = objects.held_objects(found, packet["hands"])
    print("objects:", found)
    print("hand_objects:", packet["hand_objects"])
    frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    w, h = image.width, image.height
    for item in found:
        x, y, bw, bh = item["box"]
        cv2.rectangle(frame, (int(x * w), int(y * h)), (int((x + bw) * w), int((y + bh) * h)), (0, 0, 255), 2)
        cv2.putText(frame, f"{item['label']} {item['score']:.2f}", (int(x * w), int(y * h) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    for hand, held in zip(packet["hands"], packet["hand_objects"]):
        for point in hand:
            cv2.circle(frame, (int(point[0] * w), int(point[1] * h)), 2, (255, 0, 0), -1)
        if held and held.get("label"):
            cv2.putText(frame, f"holds {held['label']}", (int(hand[0][0] * w) + 6, int(hand[0][1] * h) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{os.path.basename(path)} @ {float(when):.2f}s  red: objects  blue: hand points",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out, frame)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
