"""
Minimal PyTorch runner for Darknet YOLO models (the layer types used by YOLOv4-tiny:
convolutional, route [with groups], maxpool, upsample, yolo).

Reads the same .cfg / .weights as OpenCV DNN, so it gives the same detections, but runs on
any torch device, including an NVIDIA GPU (device="cuda").

    det = DarknetDetector(cfg, weights, size=896, device="cuda", half=True)
    boxes_xyxy, scores, class_ids = det(frame_bgr, conf=0.3, nms=0.45)
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def parse_cfg(path):
    blocks, cur = [], None
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            cur = {"type": line[1:-1].strip()}
            blocks.append(cur)
        else:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return blocks[0], blocks[1:]  # [net], layers


def _ints(s):
    return [int(x) for x in s.split(",") if x.strip()]


class Darknet(nn.Module):
    def __init__(self, cfg_path):
        super().__init__()
        self.net_info, self.blocks = parse_cfg(cfg_path)
        self.layers = nn.ModuleList()
        self.yolo = []  # per yolo layer: (layer index, anchors [n,2] in pixels, scale_x_y, num classes)
        out_ch, ch = [], int(self.net_info.get("channels", 3))
        for i, b in enumerate(self.blocks):
            t, mod = b["type"], nn.Identity()
            if t == "convolutional":
                bn = int(b.get("batch_normalize", 0))
                k, s, f = int(b["size"]), int(b.get("stride", 1)), int(b["filters"])
                pad = (k - 1) // 2 if int(b.get("pad", 0)) else int(b.get("padding", 0))
                mod = nn.Sequential()
                mod.add_module("conv", nn.Conv2d(ch, f, k, s, pad, bias=not bn))
                if bn:
                    mod.add_module("bn", nn.BatchNorm2d(f, eps=1e-5))
                act = b.get("activation", "linear")
                if act == "leaky":
                    mod.add_module("act", nn.LeakyReLU(0.1, inplace=True))
                elif act != "linear":
                    raise ValueError(f"unsupported activation: {act}")
                ch = f
            elif t == "route":
                idx = [l if l >= 0 else i + l for l in _ints(b["layers"])]
                b["_idx"] = idx
                groups = int(b.get("groups", 1))
                ch = sum(out_ch[j] for j in idx) // groups
            elif t == "maxpool":
                b["_k"], b["_s"] = int(b["size"]), int(b.get("stride", 1))
            elif t == "upsample":
                b["_s"] = int(b.get("stride", 2))
            elif t == "yolo":
                mask = _ints(b["mask"])
                a = np.array(_ints(b["anchors"]), dtype=np.float32).reshape(-1, 2)[mask]
                self.yolo.append((i, torch.from_numpy(a), float(b.get("scale_x_y", 1.0)), int(b["classes"])))
            else:
                raise ValueError(f"unsupported layer type: {t}")
            self.layers.append(mod)
            out_ch.append(ch)

    def forward(self, x):
        outs, yolo_raw = [], []
        for i, (b, mod) in enumerate(zip(self.blocks, self.layers)):
            t = b["type"]
            if t == "convolutional":
                x = mod(x)
            elif t == "route":
                x = torch.cat([outs[j] for j in b["_idx"]], 1)
                g = int(b.get("groups", 1))
                if g > 1:
                    gid = int(b.get("group_id", 0))
                    c = x.shape[1] // g
                    x = x[:, gid * c:(gid + 1) * c]
            elif t == "maxpool":
                k, s = b["_k"], b["_s"]
                if s == 1:  # darknet keeps size for stride-1 pools
                    x = F.max_pool2d(F.pad(x, (0, k - 1, 0, k - 1), mode="replicate"), k, 1)
                else:
                    x = F.max_pool2d(x, k, s)
            elif t == "upsample":
                x = F.interpolate(x, scale_factor=b["_s"], mode="nearest")
            elif t == "yolo":
                yolo_raw.append(x)
            outs.append(x)
        return yolo_raw

    def load_darknet_weights(self, path):
        with open(path, "rb") as f:
            major, minor, _ = np.fromfile(f, dtype=np.int32, count=3)
            np.fromfile(f, dtype=np.int64 if major * 10 + minor >= 2 else np.int32, count=1)  # images seen
            w = np.fromfile(f, dtype=np.float32)
        p = 0

        def take(t):
            nonlocal p
            n = t.numel()
            t.data.copy_(torch.from_numpy(w[p:p + n]).view_as(t))
            p += n

        for b, mod in zip(self.blocks, self.layers):
            if b["type"] != "convolutional":
                continue
            conv = mod.conv
            if "bn" in mod._modules:  # darknet order: beta, gamma, mean, var, then conv weights
                bn = mod.bn
                for t in (bn.bias, bn.weight, bn.running_mean, bn.running_var):
                    take(t)
            else:
                take(conv.bias)
            take(conv.weight)
        if p != len(w):
            raise ValueError(f"weights do not match cfg: used {p} of {len(w)} values")


class DarknetDetector:
    """Darknet YOLO on a torch device. Pre/post-processing mirrors cv2.dnn_DetectionModel
    (plain resize, RGB, /255; score = objectness * class prob; per-class NMS)."""

    def __init__(self, cfg, weights, size, device="cuda", half=False):
        if size % 32:
            raise ValueError("input size must be a multiple of 32")
        self.size, self.device = size, torch.device(device)
        self.half = half and self.device.type == "cuda"
        model = Darknet(cfg)
        model.load_darknet_weights(weights)
        model.eval().to(self.device)
        if self.half:
            model.half()
        self.model = model
        self.yolo = [(a.to(self.device), sxy, nc) for _, a, sxy, nc in model.yolo]
        torch.backends.cudnn.benchmark = True

    @torch.inference_mode()
    def __call__(self, frame_bgr, conf, nms):
        H, W = frame_bgr.shape[:2]
        img = cv2.resize(frame_bgr, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(img).to(self.device, non_blocking=True)
        x = x[..., [2, 1, 0]].permute(2, 0, 1).unsqueeze(0)  # BGR->RGB, HWC->NCHW
        x = (x.half() if self.half else x.float()) / 255.0

        boxes, scores = [], []
        for raw, (anchors, sxy, nc) in zip(self.model(x), self.yolo):
            n, _, gh, gw = raw.shape
            na = anchors.shape[0]
            p = raw.float().view(n, na, 5 + nc, gh, gw).permute(0, 1, 3, 4, 2)[0]  # [na, gh, gw, 5+nc]
            gy, gx = torch.meshgrid(torch.arange(gh, device=p.device), torch.arange(gw, device=p.device), indexing="ij")
            xy = torch.sigmoid(p[..., :2]) * sxy - 0.5 * (sxy - 1)
            cx = (xy[..., 0] + gx) / gw
            cy = (xy[..., 1] + gy) / gh
            bw = torch.exp(p[..., 2]) * anchors[:, 0].view(na, 1, 1) / self.size
            bh = torch.exp(p[..., 3]) * anchors[:, 1].view(na, 1, 1) / self.size
            sc = torch.sigmoid(p[..., 4:5]) * torch.sigmoid(p[..., 5:])  # objectness * class prob
            boxes.append(torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1).reshape(-1, 4))
            scores.append(sc.reshape(-1, nc))
        boxes, scores = torch.cat(boxes), torch.cat(scores)
        best, cls = scores.max(1)
        keep = best > conf
        boxes, best, cls = boxes[keep], best[keep], cls[keep]
        if boxes.numel():
            # whole-pixel boxes built exactly like cv2.dnn_DetectionModel (int centre and size,
            # integer half-width, clipped to the frame), so both devices give identical boxes
            cx = ((boxes[:, 0] + boxes[:, 2]) / 2 * W).trunc()
            cy = ((boxes[:, 1] + boxes[:, 3]) / 2 * H).trunc()
            bw = ((boxes[:, 2] - boxes[:, 0]) * W).trunc()
            bh = ((boxes[:, 3] - boxes[:, 1]) * H).trunc()
            x1 = (cx - torch.div(bw, 2, rounding_mode="trunc")).clamp(0, W - 1)
            y1 = (cy - torch.div(bh, 2, rounding_mode="trunc")).clamp(0, H - 1)
            bw = torch.minimum(bw, W - x1).clamp(min=1)
            bh = torch.minimum(bh, H - y1).clamp(min=1)
            boxes = torch.stack([x1, y1, x1 + bw, y1 + bh], 1)
            k = torchvision.ops.batched_nms(boxes, best, cls, nms)
            boxes, best, cls = boxes[k], best[k], cls[k]
        return boxes.cpu().numpy(), best.cpu().numpy(), cls.cpu().numpy()
