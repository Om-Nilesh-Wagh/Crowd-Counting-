# People-R-People + BoT-SORT person tracking

Detects people in drone or CCTV video with the People-R-People Darknet/YOLO model
(fine-tuned on VisDrone) and tracks them with BoT-SORT (motion and box overlap only, no appearance ReID model).

## Contents

```
track_persons_prp_botsort.py           main script
darknet_torch.py                       PyTorch runner for the model, used by --device cuda
requirements.txt
models/
  people-r-people.cfg                  Darknet network config (896x896, classes: person, head)
  people-r-people.names
  people-r-people_visdrone.weights     detector weights (VisDrone fine-tune, default)
  people-r-people_uav.weights          alternative weights (UAV fine-tune), same cfg
```

## Setup

Use Python 3.10 or 3.11 (tested on Linux and Windows):

```
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

By default everything runs on the CPU; no GPU or CUDA is needed. `requirements.txt` installs the
CPU-only builds of torch and torchvision. For an NVIDIA GPU see below.

## Run

```
python track_persons_prp_botsort.py --source video.mp4 --output out/video_tracked.mp4
python track_persons_prp_botsort.py --source rtsp://user:pass@ip:554/stream1    # live stream
python track_persons_prp_botsort.py --source 0                                  # webcam
python track_persons_prp_botsort.py --source video.mp4 --weights models/people-r-people_uav.weights  # UAV weights
```

RTSP streams are read over TCP (also on Windows), which avoids lost frames over VPNs and Wi-Fi.
Put the URL in quotes; encode special characters in the password (`@` → `%40`).

The script finds the files in `models/` by itself, so you can run it from any directory.

Outputs (only with `--output`):
- `<name>.mp4`: video with boxes and track IDs drawn on
- `<name>_tracks.txt`: tracks in MOT format, one line per box:
  `frame,id,x,y,w,h,conf,-1,-1,-1` (frame numbers start at 1)

Live view: `--display auto` (default) opens a window if there is a screen, otherwise
it streams to http://localhost:8080. Use `--display none` for no live view.

## Useful options

| Option | Default | Notes |
|---|---|---|
| `--input-size` | 896 | Smaller is faster but misses small people; 640 is a good trade-off, 416 misses about half in drone video |
| `--weights` | VisDrone weights | Use `models/people-r-people_uav.weights` for the UAV model |
| `--conf` | 0.3 | Lower it (e.g. 0.2) to keep tiny people detected |
| `--track-buffer` | 60 | Frames a lost track is kept; raise it to reduce ID switches |
| `--device` | cpu | `cpu` = OpenCV DNN; `cuda` = NVIDIA GPU via PyTorch (same detections, see below) |
| `--half` | off | With `--device cuda`: run the model in FP16. Was slower on a GTX 1650; benchmark before using |

## NVIDIA GPU (optional)

`--device cuda` runs the same model with PyTorch on an NVIDIA GPU (code in `darknet_torch.py`).
It needs the CUDA build of torch instead of the CPU one (about 2.5 GB download):

```
python -m pip install --force-reinstall --no-deps torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python track_persons_prp_botsort.py --source video.mp4 --device cuda
```

Without it, `--device cuda` stops with a message and `--device cpu` keeps working.
The CUDA path gives the same boxes, scores and tracks as the CPU path.

Measured on a laptop (Ryzen 9 5900HS, GTX 1650 Max-Q 4 GB), 1080p drone video, whole pipeline:

| Device | `--input-size 896` | `--input-size 640` |
|---|---|---|
| `cpu` | 4.9 fps | 9.1 fps |
| `cuda` | 20.3 fps | 28.4 fps |

Speed on CPU at 896 for 1080p video was about 13 fps on the test machine; it depends on the CPU.
