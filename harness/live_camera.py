"""Live camera client for live_server.py: grabs the webcam (or a video file), posts each frame, shows the six panels.

Runs on the host with Anaconda's Python (cv2, requests). Keys in the window: q quits, s saves a still to
results/panels/live_<time>.jpg, r resets the detector session on the server.

  python harness/live_camera.py                     # webcam 0, 15 fps
  python harness/live_camera.py --source 1          # another camera
  python harness/live_camera.py --source clip.mp4   # a file as the camera
  python harness/live_camera.py --headless --seconds 10 --save results/panels/live_test.jpg   # no window
"""
import argparse
import os
import sys
import time

import cv2
import requests

W, H = 640, 360


def fit_16_9(frame):
    """Scale to 640 wide keeping the aspect ratio, then centre-crop (a 4:3 webcam) or letterbox to 640 x 360.
    Squashing a 4:3 frame into 16:9 would shrink every vertical distance the detector measures by a quarter."""
    import numpy as np

    height = max(1, round(frame.shape[0] * W / frame.shape[1]))
    scaled = cv2.resize(frame, (W, height), interpolation=cv2.INTER_AREA)
    if height >= H:
        top = (height - H) // 2
        return scaled[top:top + H]
    canvas = np.zeros((H, W, 3), dtype=scaled.dtype)
    top = (H - height) // 2
    canvas[top:top + height] = scaled
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera index or a video file")
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--headless", action="store_true", help="no window (for tests)")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until q)")
    parser.add_argument("--save", default="", help="headless: write the last composite here")
    parser.add_argument("--scale", type=float, default=0.8, help="window scale of the 1920x720 composite")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) and os.name == "nt" else cv2.VideoCapture(source)
    if not capture.isOpened():
        sys.exit(f"cannot open camera/source {args.source}")
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    is_file = not isinstance(source, int)
    file_fps = capture.get(cv2.CAP_PROP_FPS) if is_file else 0.0
    try:
        requests.get(f"{args.server}/health", timeout=5).raise_for_status()
    except Exception as exc:
        sys.exit(f"live_server.py is not answering at {args.server}: {exc}")
    requests.post(f"{args.server}/reset", timeout=5)
    if not args.headless:
        cv2.namedWindow("pill intake: live inference", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("pill intake: live inference", int(3 * W * args.scale), int(2 * H * args.scale))

    started = time.monotonic()
    sent = shown = 0
    last_capture = 0.0
    latencies, inferences = [], []
    composite = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if is_file and file_fps > 0:
            # Play a file at the camera rate: skip frames so the server sees args.fps frames a second of video time.
            capture_time = sent / args.fps
            frame_time = capture.get(cv2.CAP_PROP_POS_FRAMES) / file_fps
            if frame_time < capture_time:
                continue
        else:
            capture_time = time.time()
            if capture_time - last_capture < 1.0 / args.fps:
                continue
        last_capture = capture_time
        resized = fit_16_9(frame)
        ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        t_send = time.monotonic()
        try:
            reply = requests.post(f"{args.server}/frame", params={"t": f"{capture_time:.3f}"}, data=encoded.tobytes(),
                                  headers={"Content-Type": "image/jpeg"}, timeout=10)
        except requests.RequestException as exc:
            print("server error:", exc)
            break
        latency = time.monotonic() - t_send
        sent += 1
        latencies.append(latency)
        inferences.append(float(reply.headers.get("X-Inference-Ms", "0")))
        if reply.status_code == 200:
            import numpy as np
            composite = cv2.imdecode(np.frombuffer(reply.content, np.uint8), cv2.IMREAD_COLOR)
            shown += 1
            if not args.headless:
                cv2.imshow("pill intake: live inference", composite)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    out = f"results/panels/live_{time.strftime('%H%M%S')}.jpg"
                    os.makedirs("results/panels", exist_ok=True)
                    cv2.imwrite(out, composite)
                    print("saved", out)
                if key == ord("r"):
                    requests.post(f"{args.server}/reset", timeout=5)
                    print("detector session reset")
        if sent % 30 == 0:
            elapsed = time.monotonic() - started
            print(f"{sent} frames in {elapsed:.1f} s = {sent / elapsed:.1f} fps; round trip {1000 * sum(latencies[-30:]) / 30:.0f} ms, "
                  f"inference {sum(inferences[-30:]) / 30:.0f} ms; stage {reply.headers.get('X-Stage')} verdict {reply.headers.get('X-Verdict')}",
                  flush=True)
        if args.seconds and time.monotonic() - started >= args.seconds:
            break
    capture.release()
    if not args.headless:
        cv2.destroyAllWindows()
    if args.save and composite is not None:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        cv2.imwrite(args.save, composite)
        print("saved", args.save)
    elapsed = time.monotonic() - started
    if sent:
        print(f"done: {sent} frames in {elapsed:.1f} s = {sent / elapsed:.1f} fps; median round trip "
              f"{1000 * sorted(latencies)[len(latencies) // 2]:.0f} ms, median inference {sorted(inferences)[len(inferences) // 2]:.0f} ms")


if __name__ == "__main__":
    main()
