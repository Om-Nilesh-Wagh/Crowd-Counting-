"""
Live person detection (People-R-People, Darknet/YOLO via OpenCV DNN) + tracking (BoT-SORT, boxmot)
on a video file or RTSP stream.

Usage:
    python track_persons_prp_botsort.py --source /path/video.mp4
    python track_persons_prp_botsort.py --source rtsp://user:pass@192.168.1.10:554/stream1
    python track_persons_prp_botsort.py --source video.mp4 --output out.mp4   # also save
    python track_persons_prp_botsort.py --source 0                            # webcam
    python track_persons_prp_botsort.py --source video.mp4 --input-size 416   # faster, misses small people
    python track_persons_prp_botsort.py --source video.mp4 --device cuda      # NVIDIA GPU (CUDA build of torch)

Live view (--display):
    auto    (default) OpenCV window if a GUI + $DISPLAY is available, else browser stream
    window  OpenCV window (needs non-headless opencv-python and a display / ssh -X)
    web     MJPEG stream -> open http://localhost:8080 in a browser
            (in remote VS Code, forward port 8080 from the PORTS tab)
    none    no live view (use with --output)
Press q in the window / Ctrl+C in the terminal to stop.

Saved only if --output is given:
    <output>.mp4          annotated video
    <output>_tracks.txt   MOT format: frame,id,x,y,w,h,conf,-1,-1,-1  (frame is 1-based)
"""
import argparse
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# RTSP over TCP is far more reliable than UDP (no smeared / grey frames, and UDP is often lost over
# a VPN so no frame ever decodes). Must be set before cv2 opens a stream.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
if os.name == "nt":
    # On Windows, the pip OpenCV's FFmpeg plugin reads the environment through msvcrt.dll, which keeps its
    # own copy taken at process start, so os.environ changes made here never reach it. Write it there too.
    # Harmless for OpenCV builds that don't need it; Linux/macOS skip this (os.environ works there).
    try:
        import ctypes
        ctypes.cdll.msvcrt._putenv(
            f"OPENCV_FFMPEG_CAPTURE_OPTIONS={os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']}".encode())
    except (OSError, AttributeError):
        pass

import cv2
import numpy as np

from boxmot.trackers.bbox.botsort import BotSort

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"  # everything needed ships next to this script
PRP_CFG = MODELS_DIR / "people-r-people.cfg"  # classes=2 (person, head)
PRP_WEIGHTS = MODELS_DIR / "people-r-people_visdrone.weights"
PERSON_ID = 0  # people-r-people.names: 0=person, 1=head


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file, rtsp://... / http://... URL, or webcam index")
    p.add_argument("--output", default=None, help="save annotated video here (optional)")
    p.add_argument("--display", default="auto", choices=["auto", "window", "web", "none"])
    p.add_argument("--port", type=int, default=8080, help="port for --display web")
    p.add_argument("--host", default="127.0.0.1", help="bind address for --display web (0.0.0.0 = LAN)")
    p.add_argument("--max-width", type=int, default=1280, help="downscale the live view to this width")
    p.add_argument("--cfg", default=str(PRP_CFG), help="Darknet .cfg")
    p.add_argument("--weights", default=str(PRP_WEIGHTS), help="Darknet .weights (must match --cfg)")
    p.add_argument("--input-size", type=int, default=896, help="network input size (multiple of 32)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cpu = OpenCV DNN; cuda = NVIDIA GPU via PyTorch (needs the CUDA build of torch)")
    p.add_argument("--half", action="store_true", help="with --device cuda: run the model in FP16")
    p.add_argument("--conf", type=float, default=0.3, help="detector score threshold")
    p.add_argument("--nms", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--track-buffer", type=int, default=60, help="frames to keep lost tracks")
    p.add_argument("--cmc", default="sof", help="camera motion compensation: sof/ecc/orb/sift")
    return p.parse_args()


# ----------------------------------------------------------------------------- video input
class LatestFrameReader:
    """Reads a live stream in a background thread and keeps only the newest frame.

    Without this, frames queue up inside FFmpeg while the detector is busy and the live
    view falls further and further behind real time. Reconnects if the stream drops.
    """

    def __init__(self, src, reconnect_delay=2.0):
        self.src, self.reconnect_delay = src, reconnect_delay
        self.cap = self._open()
        self.frame, self.seq, self.running = None, 0, True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG) if isinstance(self.src, str) else cv2.VideoCapture(self.src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                if not self.running:
                    break
                print(f"[stream] read failed, reconnecting in {self.reconnect_delay}s ...")
                self.cap.release()
                time.sleep(self.reconnect_delay)
                self.cap = self._open()
                continue
            with self.cond:
                self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()

    def read(self, last_seq, timeout=10.0):
        """Block until a frame newer than last_seq arrives. Returns (ok, frame, seq)."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq > last_seq or not self.running, timeout):
                return False, None, last_seq
            return self.frame is not None, self.frame, self.seq

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        # stop and join the reader thread BEFORE releasing: closing a capture while another
        # thread is inside cap.read() aborts FFmpeg (fctx->async_lock assertion)
        self.running = False
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=5)
        self.cap.release()


def is_stream(src):
    return isinstance(src, int) or src.lower().startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://"))


# ----------------------------------------------------------------------------- live view
class MJPEGServer:
    """Serves the latest annotated frame as an MJPEG stream viewable in any browser."""

    def __init__(self, host, port):
        self.jpeg, self.cond = None, threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep the terminal quiet
                pass

            def do_GET(self):
                if self.path != "/stream":
                    page = b'<html><body style="margin:0;background:#111"><img src="/stream" style="max-width:100%;height:auto"></body></html>'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(page)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with server.cond:
                            server.cond.wait(timeout=5)
                            jpg = server.jpeg
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        print(f"[web] live view at http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}")

    def update(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.cond.notify_all()

    def close(self):
        self.httpd.shutdown()


def opencv_has_gui():
    info = cv2.getBuildInformation()
    gui_line = next((l for l in info.splitlines() if l.strip().startswith("GUI:")), "")
    return "NONE" not in gui_line.upper() and bool(os.environ.get("DISPLAY") or os.name == "nt")


# ----------------------------------------------------------------------------- detection / drawing
def load_detector(cfg, weights, size, device="cpu", half=False):
    """Return detect(frame_bgr, conf, nms) -> (boxes_xyxy, scores, class_ids).

    cpu  : OpenCV DNN (no extra installs)
    cuda : the same model in PyTorch on an NVIDIA GPU (needs the CUDA build of torch);
           gives the same boxes and scores as the cpu path
    """
    for f in (cfg, weights):
        if not Path(f).is_file():
            raise SystemExit(f"Not found: {f}")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(
                f"--device cuda: no CUDA GPU usable by torch {torch.__version__}. Install the CUDA build:\n"
                "  python -m pip install --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 "
                "--index-url https://download.pytorch.org/whl/cu121\n"
                "or run with --device cpu.")
        from darknet_torch import DarknetDetector
        return DarknetDetector(cfg, weights, size, device="cuda", half=half)

    net = cv2.dnn.readNetFromDarknet(cfg, weights)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    model = cv2.dnn_DetectionModel(net)
    model.setInputParams(scale=1 / 255.0, size=(size, size), swapRB=True)  # Darknet: RGB, 0..1, plain resize

    def detect(frame_bgr, conf, nms):
        class_ids, scores, boxes = model.detect(frame_bgr, confThreshold=conf, nmsThreshold=nms)
        xywh = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        xyxy = np.hstack([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]])
        return xyxy, np.asarray(scores, dtype=np.float32).reshape(-1), np.asarray(class_ids).reshape(-1)

    return detect


def detect_persons(detect, frame_bgr, conf, nms):
    """Run People-R-People on a BGR frame; return Nx6 [x1,y1,x2,y2,score,cls] for persons."""
    xyxy, scores, class_ids = detect(frame_bgr, conf, nms)
    keep = class_ids == PERSON_ID  # drop "head" boxes
    if not keep.any():
        return np.empty((0, 6), dtype=np.float32)
    sc = scores[keep][:, None]
    cls = np.zeros((sc.shape[0], 1), dtype=np.float32)  # single class for the tracker
    return np.hstack([xyxy[keep], sc, cls]).astype(np.float32)


BOX_COLOR = (0, 255, 0)  # green (OpenCV uses BGR order)


def draw(frame, tracks, frame_idx, fps):
    n = 0 if tracks is None else len(tracks)
    for t in (tracks if n else []):
        x1, y1, x2, y2 = map(int, t[:4])
        tid, score = int(t[4]), float(t[5])
        c = BOX_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.putText(frame, f"ID {tid}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    hud = f"Persons: {n}   FPS: {fps:.1f}   frame {frame_idx}"
    cv2.rectangle(frame, (0, 0), (12 + 15 * len(hud), 42), (0, 0, 0), -1)
    cv2.putText(frame, hud, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


# ----------------------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress immediately even when piped to a log
    args = parse_args()
    device = args.device
    src = int(args.source) if args.source.isdigit() else args.source
    live = is_stream(src)

    # ---- live view mode ----
    mode = args.display
    if mode == "auto":
        mode = "window" if opencv_has_gui() else "web"
    if mode == "window" and not opencv_has_gui():
        raise SystemExit("OpenCV has no GUI support or no $DISPLAY. Use --display web, or "
                         "`pip uninstall opencv-python-headless && pip install --force-reinstall opencv-python`.")
    print(f"[info] source={'stream' if live else 'file'}  display={mode}  device={device}")

    # ---- detector ----
    model = load_detector(args.cfg, args.weights, args.input_size, device, args.half)
    if device == "cuda":
        import torch
        backend = f"torch cuda ({torch.cuda.get_device_name(0)}){' fp16' if args.half else ''}"
    else:
        backend = "opencv dnn cpu"
    print(f"[info] detector: {Path(args.weights).name}  input {args.input_size}  {backend}")


    # ---- input ----
    if live:
        reader = LatestFrameReader(src)
        ok, frame, seq = reader.read(0, timeout=20)
        if not ok:
            reader.release()
            raise SystemExit(f"Cannot read from stream: {args.source}")
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open source: {args.source}")
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read first frame: {args.source}")
    src_fps = (reader if live else cap).get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 <= src_fps <= 120 else 25.0  # streams often report 0 or junk
    h, w = frame.shape[:2]

    tracker = BotSort(
        reid_model=None,
        with_reid=False,  # motion + IoU only, no appearance ReID model
        use_cmc=True,
        cmc_method=args.cmc,
        frame_rate=int(round(src_fps)),
        track_high_thresh=max(args.conf, 0.25),
        track_low_thresh=0.1,
        new_track_thresh=max(args.conf, 0.3),
        track_buffer=args.track_buffer,
        match_thresh=0.8,
    )

    # ---- optional saving ----
    writer = mot_file = None
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
        mot_file = open(out_path.with_name(out_path.stem + "_tracks.txt"), "w")

    web = MJPEGServer(args.host, args.port) if mode == "web" else None
    if mode == "window":
        cv2.namedWindow("People-R-People + BoT-SORT", cv2.WINDOW_NORMAL)

    frame_idx, fps, t_prev = 0, 0.0, time.time()
    try:
        while True:
            frame_idx += 1
            dets = detect_persons(model, frame, args.conf, args.nms)
            tracks = tracker.update(dets, frame)  # -> [x1,y1,x2,y2,id,conf,cls,det_idx]

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if frame_idx > 1 else 0.0
            t_prev = now

            if mot_file is not None and tracks is not None:
                for t in tracks:
                    x1, y1, x2, y2 = map(int, t[:4])
                    mot_file.write(f"{frame_idx},{int(t[4])},{x1},{y1},{x2 - x1},{y2 - y1},{float(t[5]):.3f},-1,-1,-1\n")

            vis = draw(frame, tracks, frame_idx, fps)
            if writer is not None:
                writer.write(vis)
            if mode != "none":
                if vis.shape[1] > args.max_width:
                    s = args.max_width / vis.shape[1]
                    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                if web:
                    web.update(vis)
                else:
                    cv2.imshow("People-R-People + BoT-SORT", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            elif frame_idx % 50 == 0:
                print(f"frame {frame_idx}  persons {0 if tracks is None else len(tracks)}  fps {fps:.1f}")

            # next frame: newest one for streams (drops stale frames), sequential for files
            if live:
                ok, frame, seq = reader.read(seq)
            else:
                ok, frame = cap.read()
            if not ok:
                print("[info] end of video" if not live else "[info] stream timed out")
                break
    except KeyboardInterrupt:
        print("\n[info] stopped by user")
    finally:
        (reader if live else cap).release()
        if writer is not None:
            writer.release()
            mot_file.close()
            print(f"Saved video  : {args.output}\nSaved tracks : {mot_file.name}")
        if web:
            web.close()
        if mode == "window":
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
