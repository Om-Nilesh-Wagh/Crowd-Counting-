"""
Live person detection (People-R-People or RF-DETR, optionally with SAHI slicing) + tracking
(BoT-SORT, boxmot) on a video file or RTSP stream.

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
    <output>.mp4          video with a smoothed person count overlaid
    <output>_tracks.txt   MOT format: frame,id,x,y,w,h,conf,-1,-1,-1  (frame is 1-based)
"""
import argparse
from collections import deque
import os
import sys
from statistics import median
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
    p.add_argument("--fullscreen", action="store_true", help="open the OpenCV view fullscreen (default is a normal window)")
    p.add_argument("--port", type=int, default=8080, help="port for --display web")
    p.add_argument("--host", default="127.0.0.1", help="bind address for --display web (0.0.0.0 = LAN)")
    p.add_argument("--max-width", type=int, default=1280,
                   help="maximum width for the live window or browser view")
    p.add_argument("--cfg", default=str(PRP_CFG), help="Darknet .cfg")
    p.add_argument("--weights", default=str(PRP_WEIGHTS), help="Darknet .weights (must match --cfg)")
    p.add_argument("--input-size", type=int, default=896, help="network input size (multiple of 32)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cpu = OpenCV DNN; cuda = NVIDIA GPU via PyTorch (needs the CUDA build of torch)")
    p.add_argument("--half", action="store_true", help="with --device cuda: run the model in FP16")
    p.add_argument("--model", choices=["prp", "rfdetr"], default="prp",
                   help="detector: existing People-R-People Darknet model or local RF-DETR")
    p.add_argument("--rfdetr-weights", default=str(HERE / "finetuned_rfdetr.pth"),
                   help="RF-DETR checkpoint (default: finetuned_rfdetr.pth if present)")
    p.add_argument("--rfdetr-variant", choices=["Nano", "Small", "Medium", "Base", "Large"], default="Base",
                   help="RF-DETR architecture matching the checkpoint (default: Base)")
    p.add_argument("--rfdetr-image-size", type=int, default=560,
                   help="RF-DETR inference resolution; must match the fine-tuned checkpoint")
    p.add_argument("--sahi", action="store_true", help="use SAHI sliced inference for small objects")
    p.add_argument("--slice-size", type=int, default=640, help="SAHI tile height and width in pixels")
    p.add_argument("--slice-overlap", type=float, default=0.2,
                   help="SAHI overlap ratio on each tile edge (0 to less than 1)")
    p.add_argument("--conf", type=float, default=0.3,
                   help="detector and new-track score threshold; lower to detect more people (may add false positives)")
    p.add_argument("--count-update-interval", type=float, default=1.0,
                   help="minimum seconds between displayed count updates")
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
                    page = (b'<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">'
                            b'<style>html,body{width:100%;height:100%;margin:0;background:#101418;overflow:hidden}'
                            b'img{display:block;width:100vw;height:100vh;object-fit:contain}</style></head>'
                            b'<body><img src="/stream" alt="Live crowd count"></body></html>')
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


def load_sahi_detector(args):
    """Create a SAHI model adapter for the selected detector."""
    try:
        from sahi import AutoDetectionModel
        from sahi.models.base import DetectionModel
        from sahi.prediction import ObjectPrediction
        from sahi.predict import get_prediction, get_sliced_prediction
    except ImportError as exc:
        raise SystemExit("SAHI is required for RF-DETR and --sahi. Install it with: pip install sahi") from exc

    if args.model == "rfdetr":
        weights = Path(args.rfdetr_weights)
        if args.device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise SystemExit(f"--device cuda requested, but torch {torch.__version__} cannot use CUDA")
        try:
            detection_model = AutoDetectionModel.from_pretrained(
                model_type="roboflow",
                model=f"RFDETR{args.rfdetr_variant}",
                model_path=str(weights) if weights.is_file() else None,
                category_mapping={"0": "person"},
                image_size=args.rfdetr_image_size,
                confidence_threshold=args.conf,
                device="cuda:0" if args.device == "cuda" else "cpu",
            )
        except (ImportError, ModuleNotFoundError) as exc:
            raise SystemExit("RF-DETR requires the rfdetr package. Install it with: pip install rfdetr") from exc
        if args.device == "cuda" and args.half:
            print("[info] RF-DETR manages precision internally; --half is ignored for this model")
        return detection_model, get_prediction, get_sliced_prediction

    detect = load_detector(args.cfg, args.weights, args.input_size, args.device, args.half)

    class PeopleRPeopleSahiModel(DetectionModel):
        """Expose the existing Darknet detector through SAHI's model interface."""

        def set_model(self, model, **kwargs):
            self.model = model

        def load_model(self):
            if self.model is None:
                raise RuntimeError("People-R-People detector was not provided")

        def perform_inference(self, image):
            # SAHI passes RGB arrays; the existing OpenCV wrapper accepts BGR.
            self._original_predictions = self.model(cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                                    self.confidence_threshold, args.nms)

        def _create_object_prediction_list_from_original_predictions(
                self, shift_amount_list=None, full_shape_list=None):
            boxes, scores, class_ids = self._original_predictions
            shift_amount = (shift_amount_list or [[0, 0]])[0]
            full_shape = (full_shape_list or [None])[0]
            predictions = []
            for box, score, class_id in zip(boxes, scores, class_ids):
                if int(class_id) != PERSON_ID:
                    continue
                predictions.append(ObjectPrediction(
                    bbox=box.tolist(),
                    category_id=0,
                    category_name="person",
                    score=float(score),
                    shift_amount=shift_amount,
                    full_shape=full_shape,
                ))
            self._object_prediction_list_per_image = [predictions]

    detection_model = PeopleRPeopleSahiModel(
        model=detect,
        device="cuda:0" if args.device == "cuda" else "cpu",
        confidence_threshold=args.conf,
        category_mapping={"0": "person"},
    )
    return detection_model, get_prediction, get_sliced_prediction


def run_sahi_detection(detection_model, get_prediction, get_sliced_prediction, frame_bgr, args):
    """Run SAHI full-frame or sliced inference and return tracker-format person boxes."""
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if args.sahi:
        result = get_sliced_prediction(
            frame_rgb,
            detection_model,
            slice_height=args.slice_size,
            slice_width=args.slice_size,
            overlap_height_ratio=args.slice_overlap,
            overlap_width_ratio=args.slice_overlap,
            postprocess_type="GREEDYNMM",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=args.nms,
            verbose=0,
        )
    else:
        result = get_prediction(frame_rgb, detection_model, verbose=0)

    rows = []
    for prediction in result.object_prediction_list:
        if prediction.category.name.lower() not in {"person", "people", "pedestrian"}:
            continue
        x1, y1, x2, y2 = prediction.bbox.to_xyxy()
        rows.append([x1, y1, x2, y2, prediction.score.value, 0])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


def draw(frame, people_count):
    x0, y0 = 18, 18
    panel_w, panel_h, radius = 182, 88, 14
    x1, y1 = min(x0 + panel_w, frame.shape[1] - 1), min(y0 + panel_h, frame.shape[0] - 1)
    if x1 <= x0 or y1 <= y0:
        return frame
    card = frame[y0:y1, x0:x1].copy()
    overlay = card.copy()
    h, w = overlay.shape[:2]
    radius = min(radius, w // 2, h // 2)
    bg = (30, 34, 39)  # dark slate, BGR
    cv2.rectangle(overlay, (radius, 0), (w - radius, h - 1), bg, -1)
    cv2.rectangle(overlay, (0, radius), (w - 1, h - radius), bg, -1)
    for center in ((radius, radius), (w - radius - 1, radius),
                   (radius, h - radius - 1), (w - radius - 1, h - radius - 1)):
        cv2.circle(overlay, center, radius, bg, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.88, card, 0.12, 0, card)
    cv2.rectangle(card, (0, 0), (w - 1, h - 1), (75, 170, 145), 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(card, "PEOPLE", (14, 23), font, 0.48, (190, 202, 207), 1, cv2.LINE_AA)
    cv2.putText(card, str(people_count), (13, 72), font, 1.65, (105, 235, 185), 2, cv2.LINE_AA)
    frame[y0:y1, x0:x1] = card
    return frame


# ----------------------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(line_buffering=True)  # show progress immediately even when piped to a log
    args = parse_args()
    if args.sahi and (args.slice_size < 1 or not 0 <= args.slice_overlap < 1):
        raise SystemExit("--slice-size must be positive and --slice-overlap must be in [0, 1)")
    if args.count_update_interval <= 0:
        raise SystemExit("--count-update-interval must be greater than zero")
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
    sahi_model = sahi_functions = None
    if args.model == "rfdetr" or args.sahi:
        sahi_model, get_prediction, get_sliced_prediction = load_sahi_detector(args)
        sahi_functions = (get_prediction, get_sliced_prediction)
        detector_label = (f"RF-DETR{args.rfdetr_variant} ({Path(args.rfdetr_weights).name})"
                          if args.model == "rfdetr" else Path(args.weights).name)
    else:
        model = load_detector(args.cfg, args.weights, args.input_size, device, args.half)
        detector_label = Path(args.weights).name
    if device == "cuda" and args.model == "prp":
        import torch
        backend = f"torch cuda ({torch.cuda.get_device_name(0)}){' fp16' if args.half else ''}"
    elif args.model == "rfdetr":
        backend = f"RF-DETR {'cuda' if device == 'cuda' else 'cpu'}"
    else:
        backend = "opencv dnn cpu"
    tile_label = f"  SAHI tiles {args.slice_size}px / overlap {args.slice_overlap:.0%}" if args.sahi else ""
    print(f"[info] detector: {detector_label}  {backend}{tile_label}")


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
        track_high_thresh=max(args.conf, 0.1),
        track_low_thresh=0.1,
        new_track_thresh=max(args.conf, 0.1),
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
        cv2.namedWindow("Crowd Count", cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty("Crowd Count", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            initial_scale = min(1.0, args.max_width / w)
            cv2.resizeWindow("Crowd Count", int(w * initial_scale), int(h * initial_scale))

    frame_idx, fps, t_prev = 0, 0.0, time.time()
    recent_counts = deque(maxlen=20)
    displayed_people = None
    last_count_update = 0.0
    try:
        while True:
            frame_idx += 1
            if sahi_model is not None:
                dets = run_sahi_detection(sahi_model, *sahi_functions, frame, args)
            else:
                dets = detect_persons(model, frame, args.conf, args.nms)
            tracks = tracker.update(dets, frame)  # -> [x1,y1,x2,y2,id,conf,cls,det_idx]
            frame_people = 0 if tracks is None else len(tracks)
            recent_counts.append(frame_people)
            # Median suppresses short-lived count spikes and drops while following sustained changes.
            stable_people = int(median(recent_counts) + 0.5)

            now = time.time()
            if displayed_people is None or now - last_count_update >= args.count_update_interval:
                displayed_people = stable_people
                last_count_update = now
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if frame_idx > 1 else 0.0
            t_prev = now

            if mot_file is not None and tracks is not None:
                for t in tracks:
                    x1, y1, x2, y2 = map(int, t[:4])
                    mot_file.write(f"{frame_idx},{int(t[4])},{x1},{y1},{x2 - x1},{y2 - y1},{float(t[5]):.3f},-1,-1,-1\n")

            vis = draw(frame, displayed_people)
            if writer is not None:
                writer.write(vis)
            if mode != "none":
                if (mode == "web" or (mode == "window" and not args.fullscreen)) and vis.shape[1] > args.max_width:
                    s = args.max_width / vis.shape[1]
                    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                if web:
                    web.update(vis)
                else:
                    cv2.imshow("Crowd Count", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            elif frame_idx % 50 == 0:
                print(f"People: {displayed_people}")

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
