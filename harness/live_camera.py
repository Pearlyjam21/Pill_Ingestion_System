"""Live camera client for live_server.py: grabs the webcam (or a video file), posts each frame, shows the six panels.

Runs on the host with Anaconda's Python (cv2, requests). Frames are sent from a worker thread while the main
loop keeps grabbing, so the camera rate is not held up by the round trip; a frame that arrives while two are
already waiting is dropped, which keeps the delay bounded. The server renders the six panels only every
--render-every frames (the rest get a 204 and are inference only), so the decision runs at the camera rate and
the picture refreshes at half of it. Keys in the window: q quits, s saves a still to
results/panels/live_<time>.jpg, r resets the detector session on the server.

  python harness/live_camera.py                     # webcam 0 at up to 30 fps, panels every 2nd frame
  python harness/live_camera.py --source 1          # another camera
  python harness/live_camera.py --source clip.mp4   # a file as the camera
  python harness/live_camera.py --reachy reachy-mini.local   # Reachy Mini's camera, streamed to this laptop
  python harness/live_camera.py --headless --seconds 10 --save results/panels/live_test.jpg   # no window

--reachy reads the robot's MJPEG stream (medcare_reachy/live_view.py, served once "Stream the camera to the
laptop's live viewer" is ticked on the robot's settings page); every model runs here. The robot's camera daemon
gives apps 10 fps, so that is the rate on Reachy (15 after the robot repo's tools/deploy_to_robot.py
--camera-ipc-fps 15 and a daemon restart).
"""
import argparse
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import requests

W, H = 640, 360


def fit_16_9(frame):
    """Scale to 640 wide keeping the aspect ratio, then centre-crop (a 4:3 webcam) or letterbox to 640 x 360.
    Squashing a 4:3 frame into 16:9 would shrink every vertical distance the detector measures by a quarter."""
    height = max(1, round(frame.shape[0] * W / frame.shape[1]))
    scaled = cv2.resize(frame, (W, height), interpolation=cv2.INTER_AREA)
    if height >= H:
        top = (height - H) // 2
        return scaled[top:top + H]
    canvas = np.zeros((H, W, 3), dtype=scaled.dtype)
    top = (H - height) // 2
    canvas[top:top + height] = scaled
    return canvas


SEND_W, SEND_H = 480, 270      # what goes to the server (the robot sends 480 wide too); the server scales it up
MAX_BODY = 15000               # bytes: see OneSendHttp


class OneSendHttp:
    """A keep-alive HTTP POST that writes the headers and the body with one send on a persistent socket.

    Through Docker Desktop's port forwarding on Windows a request costs 44 ms whenever it needs more than one TCP
    window: the `requests` library always does (headers, then body), and any body over about 16 KB does too,
    because the proxy acknowledges late. One send of under 16 KB costs 1 ms (measured 4 Nov 2026). So frames are
    encoded to fit MAX_BODY and posted in one piece."""

    def __init__(self, server):
        import urllib.parse

        parsed = urllib.parse.urlparse(server)
        self.host, self.port = parsed.hostname, parsed.port or 80
        self.sock = None

    def _connect(self):
        import socket

        self.sock = socket.create_connection((self.host, self.port), timeout=10)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def post(self, path, body=b"", content_type="application/octet-stream"):
        import http.client

        head = (f"POST {path} HTTP/1.1\r\nHost: {self.host}\r\nContent-Type: {content_type}\r\n"
                f"Content-Length: {len(body)}\r\nConnection: keep-alive\r\n\r\n").encode()
        for attempt in (1, 2):
            if self.sock is None:
                self._connect()
            try:
                self.sock.sendall(head + body)
                response = http.client.HTTPResponse(self.sock)
                response.begin()
                content = response.read()
                return response.status, {k.lower(): v for k, v in response.getheaders()}, content
            except (OSError, http.client.HTTPException):
                self.sock = None
                if attempt == 2:
                    raise


def encode_for_server(frame):
    """480 x 270 JPEG under MAX_BODY bytes: quality 75, lowered in steps when the scene is busy."""
    small = cv2.resize(fit_16_9(frame), (SEND_W, SEND_H), interpolation=cv2.INTER_AREA)
    for quality in (75, 65, 55, 45, 35):
        ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if len(encoded) <= MAX_BODY:
            break
    return encoded.tobytes()


class Sender(threading.Thread):
    """Posts frames in order; results (composite or None, headers, round trip) go to `results`."""

    def __init__(self, server, pending, results):
        super().__init__(daemon=True)
        self.server, self.pending, self.results = server, pending, results
        self.http = OneSendHttp(server)
        self.error = None

    def run(self):
        while True:
            item = self.pending.get()
            if item is None:
                return
            encoded, capture_time, want_grid = item
            started = time.monotonic()
            try:
                status, headers, content = self.http.post(
                    f"/frame?t={capture_time:.3f}&grid={'1' if want_grid else '0'}", encoded, "image/jpeg")
            except OSError as exc:
                self.error = exc
                self.results.put(None)
                return
            composite = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR) if status == 200 else None
            self.results.put((composite, headers, time.monotonic() - started))


DOCKER_DESKTOP = os.path.expandvars(r"%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe")
CONTAINER = "pill_live"


def _healthy(server):
    try:
        return requests.get(f"{server}/health", timeout=3).status_code == 200
    except requests.RequestException:
        return False


def _wait(check, seconds, what):
    started = time.monotonic()
    while time.monotonic() - started < seconds:
        if check():
            return True
        print(f"waiting for {what} ...", end="\r", flush=True)
        time.sleep(1)
    return False


def ensure_server(server, repo):
    """Start what is missing: Docker Desktop, then the live server container (fast mode: depth and objects off)."""
    import subprocess

    if _healthy(server):
        return
    work = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    docker_up = lambda: subprocess.run(["docker", "info"], capture_output=True).returncode == 0   # noqa: E731
    if not docker_up():
        if not os.path.exists(DOCKER_DESKTOP):
            sys.exit(f"Docker is not running and Docker Desktop was not found at {DOCKER_DESKTOP}")
        print("Docker is not running: starting Docker Desktop")
        subprocess.Popen([DOCKER_DESKTOP], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not _wait(docker_up, 180, "Docker"):
            sys.exit("Docker Desktop did not come up in 3 minutes")
    print("starting the live server container ...")
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    command = ["docker", "run", "-d", "--name", CONTAINER, "--no-healthcheck", "-p", "8765:8765",
               "-e", "DEPTH_INPUT_SIZE=266", "-e", "DEPTH_EVERY=100000", "-e", "OBJECT_EVERY=100000",
               "-v", f"{repo}:/src:ro", "-v", f"{work}:/work", "-w", "/work/harness",
               "--entrypoint", "python", "medcareai2-app", "-I", "-B", "/work/harness/live_server.py"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"could not start the server container:\n{result.stderr}")
    if not _wait(lambda: _healthy(server), 120, "the live server (loading the models)"):
        logs = subprocess.run(["docker", "logs", CONTAINER], capture_output=True, text=True)
        sys.exit(f"the live server did not become ready:\n{logs.stdout[-2000:]}{logs.stderr[-2000:]}")
    print("live server ready" + " " * 40)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="camera index or a video file")
    parser.add_argument("--server", default="http://localhost:8765")
    parser.add_argument("--fps", type=float, default=30.0, help="at most this many frames a second to the server")
    parser.add_argument("--render-every", type=int, default=2, help="the six panels on every Nth frame")
    parser.add_argument("--headless", action="store_true", help="no window (for tests)")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until q)")
    parser.add_argument("--save", default="", help="headless: write the last composite here")
    parser.add_argument("--scale", type=float, default=0.8, help="window scale of the 1920x720 composite")
    parser.add_argument("--repo", default="C:/medcareai/MedAiCarePlus", help="the server repo, for starting the container")
    parser.add_argument("--reachy", default="", help="Reachy Mini's host name or address: its camera instead of --source")
    args = parser.parse_args()

    if args.reachy:
        args.source = f"http://{args.reachy}:8042/api/live/stream.mjpg"
    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) and os.name == "nt" else cv2.VideoCapture(source)
    if not capture.isOpened():
        if args.reachy:
            sys.exit(f"cannot open Reachy's camera stream at {args.source}: is the robot on, the MedCare Reachy app "
                     f"running, and 'Stream the camera to the laptop's live viewer' ticked on its settings page?")
        sys.exit(f"cannot open camera/source {args.source}")
    if isinstance(source, int):
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # A network stream is a live camera (paced by the wall clock, dropping frames when busy), not a file.
    is_file = not isinstance(source, int) and not source.startswith(("http://", "https://", "rtsp://"))
    file_fps = capture.get(cv2.CAP_PROP_FPS) if is_file else 0.0
    ensure_server(args.server, args.repo)
    requests.post(f"{args.server}/reset", timeout=5)
    window = "pill intake: live inference"
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, int(3 * W * args.scale), int(2 * H * args.scale))

    pending, results = queue.Queue(maxsize=2), queue.Queue()
    sender = Sender(args.server, pending, results)
    sender.start()
    started = time.monotonic()
    sent = answered = dropped = 0
    last_capture = 0.0
    latencies, inferences = [], []
    composite = None
    stage = verdict = "-"
    grabbed_at, answered_at = [], []      # for the fps indicator: a 2 s window of each

    def rate(stamps):
        now = time.monotonic()
        while stamps and now - stamps[0] > 2.0:
            stamps.pop(0)
        return len(stamps) / 2.0

    def overlay(grid, latency):
        """The fps indicator, bottom right of panel 3: frames decided per second, the camera's own rate, and the
        delay from grab to answer."""
        text = f"{rate(answered_at):.1f} fps   camera {rate(grabbed_at):.1f}   delay {1000 * latency:.0f} ms"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)
        x, y = 3 * W - tw - 16, H - 16
        cv2.rectangle(grid, (x - 8, y - th - 8), (3 * W - 6, y + 8), (0, 0, 0), -1)
        cv2.putText(grid, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        return grid

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        grabbed_at.append(time.monotonic())
        if is_file and file_fps > 0:
            capture_time = sent / args.fps
            if capture.get(cv2.CAP_PROP_POS_FRAMES) / file_fps < capture_time:
                continue
        else:
            capture_time = time.time()
            if capture_time - last_capture < 0.85 / args.fps:    # a tolerance: the camera's own jitter at
                continue                                          # 30 fps would otherwise drop every 2nd frame
        last_capture = capture_time
        encoded = encode_for_server(frame)
        want_grid = sent % args.render_every == 0
        try:
            pending.put_nowait((encoded, capture_time, want_grid))
            sent += 1
        except queue.Full:
            dropped += 1
            if is_file:
                pending.put((encoded, capture_time, want_grid))   # a file waits instead of dropping
                sent += 1
        # Take every answer that has arrived.
        while True:
            try:
                item = results.get_nowait()
            except queue.Empty:
                break
            if item is None:
                print("server error:", sender.error)
                capture.release()
                return
            answered += 1
            answered_at.append(time.monotonic())
            grid, headers, latency = item
            latencies.append(latency)
            inferences.append(float(headers.get("x-inference-ms", "0")))
            stage, verdict = headers.get("x-stage", "-"), headers.get("x-verdict", "-")
            if grid is not None:
                composite = overlay(grid, latency)
        if not args.headless and composite is not None:
            cv2.imshow(window, composite)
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
        if sent and sent % 60 == 0 and answered:
            elapsed = time.monotonic() - started
            print(f"{sent} sent, {answered} answered, {dropped} dropped in {elapsed:.1f} s = {answered / elapsed:.1f} fps; "
                  f"round trip {1000 * sum(latencies[-60:]) / len(latencies[-60:]):.0f} ms, inference "
                  f"{sum(inferences[-60:]) / len(inferences[-60:]):.0f} ms; stage {stage} verdict {verdict}", flush=True)
        if args.seconds and time.monotonic() - started >= args.seconds:
            break
    pending.put(None)
    sender.join(timeout=5)
    while not results.empty():
        item = results.get_nowait()
        if item:
            answered += 1
            answered_at.append(time.monotonic())
            if item[0] is not None:
                composite = overlay(item[0], item[2])
    capture.release()
    if not args.headless:
        cv2.destroyAllWindows()
    if args.save and composite is not None:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        cv2.imwrite(args.save, composite)
        print("saved", args.save)
    elapsed = time.monotonic() - started
    if answered:
        print(f"done: {answered} frames answered ({dropped} dropped) in {elapsed:.1f} s = {answered / elapsed:.1f} fps; "
              f"median round trip {1000 * sorted(latencies)[len(latencies) // 2]:.0f} ms, median inference "
              f"{sorted(inferences)[len(inferences) // 2]:.0f} ms")


if __name__ == "__main__":
    main()
