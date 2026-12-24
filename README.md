# Person detection + BoT-SORT tracking

Detects people in drone or CCTV video with People-R-People or RF-DETR, then tracks them with
BoT-SORT (motion and box overlap only, no appearance ReID model). Optional SAHI sliced inference
helps detect small people by processing overlapping tiles.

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
python track_persons_prp_botsort.py --source video.mp4 --sahi                   # People-R-People + SAHI tiles
python track_persons_prp_botsort.py --source video.mp4 --model rfdetr            # RF-DETR, local default checkpoint
python track_persons_prp_botsort.py --source video.mp4 --model rfdetr --sahi     # RF-DETR + SAHI tiles
```

RTSP streams are read over TCP (also on Windows), which avoids lost frames over VPNs and Wi-Fi.
Put the URL in quotes; encode special characters in the password (`@` → `%40`).

The script finds the files in `models/` by itself, so you can run it from any directory.

Outputs (only with `--output`):
- `<name>.mp4`: video with a smoothed people count overlaid
- `<name>_tracks.txt`: tracks in MOT format, one line per box:
  `frame,id,x,y,w,h,conf,-1,-1,-1` (frame numbers start at 1)

Live view: `--display auto` (default) opens a resizable desktop window if there is a screen, otherwise
it streams to http://localhost:8080. Use `--fullscreen` to make the OpenCV window fullscreen or
`--display none` for no live view. The browser view fills the viewport while preserving the video aspect ratio.

## Useful options

| Option | Default | Notes |
|---|---|---|
| `--input-size` | 896 | Smaller is faster but misses small people; 640 is a good trade-off, 416 misses about half in drone video |
| `--weights` | VisDrone weights | Use `models/people-r-people_uav.weights` for the UAV model |
| `--conf` | 0.3 | Lower it (e.g. 0.2) to detect more faint or small people; this also lowers the tracker start threshold and can add false positives |
| `--count-update-interval` | 1.0 | Minimum seconds between displayed count changes; raise it for slower updates |
| `--track-buffer` | 60 | Frames a lost track is kept; raise it to reduce ID switches |
| `--device` | cpu | `cpu` = OpenCV DNN; `cuda` = NVIDIA GPU via PyTorch (same detections, see below) |
| `--half` | off | With `--device cuda`: run the model in FP16. Was slower on a GTX 1650; benchmark before using |
| `--model` | prp | `prp` = People-R-People; `rfdetr` = RF-DETR |
| `--rfdetr-weights` | `finetuned_rfdetr.pth` | Local RF-DETR checkpoint; omit or point to a missing file to use the selected model's pretrained weights |
| `--rfdetr-variant` | Base | RF-DETR architecture matching the checkpoint: Nano, Small, Medium, Base, or Large |
| `--rfdetr-image-size` | 560 | RF-DETR inference resolution; match the value used to fine-tune the checkpoint |
| `--sahi` | off | Run sliced inference with SAHI. Works with either detector |
| `--slice-size` | 640 | SAHI tile width and height, in pixels |
| `--slice-overlap` | 0.2 | SAHI overlap ratio, from 0 to less than 1 |

### SAHI and RF-DETR setup

Install the optional packages in the active environment:

```
python -m pip install sahi rfdetr
```

RF-DETR requires Python 3.11 or newer. The `finetuned_rfdetr.pth` file in the project root is
used by default when present; set `--rfdetr-variant` and `--rfdetr-image-size` to match how that
checkpoint was trained. SAHI can also run RF-DETR without a local checkpoint by loading the
selected model's pretrained weights.

For dense or distant crowds, start with `--sahi --slice-size 640 --slice-overlap 0.2`. Smaller
tiles can improve the effective detail per person but increase inference time. SAHI merges
overlapping tile detections before they are passed to BoT-SORT.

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
