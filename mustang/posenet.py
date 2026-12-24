"""A small network that finds the car in a camera frame: position and heading.

It replaces hand-tuned colour ranges, which have to be redone whenever the light
changes. Input is a half-size frame (640x360 BGR for a 1280x720 camera); output
is a coarse map, one cell per 4x4 input pixels, with five values per cell:
how likely the car's centre is there, where in the cell, and the heading as
cosine and sine.
"""
import numpy as np
import torch
from torch import nn

STRIDE = 4          # input pixels per output cell
HALF = 2            # the network sees frames at half the camera's size


def _block(i, o, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(o),
        nn.ReLU(inplace=True),
    )


class PoseNet(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        a, b = max(8, width // 3), max(16, 2 * width // 3)   # 32 and 64 at the full width of 96
        self.body = nn.Sequential(
            _block(3, a, 2), _block(a, b, 2),
            _block(b, width), _block(width, width, dilation=2), _block(width, width, dilation=4),
            _block(width, width, dilation=2), _block(width, width),
        )
        self.head = nn.Conv2d(width, 5, 1)
        nn.init.constant_(self.head.bias[:1], -4.0)  # start out saying "no car" everywhere

    def forward(self, x):
        """x: N x 3 x H x W, values 0..1. Returns N x 5 x H/4 x W/4 (heat is a logit)."""
        return self.head(self.body(x))


def decode(out):
    """Network output -> per image (confidence, x, y, heading) in input pixels."""
    n, _, h, w = out.shape
    heat = out[:, 0].sigmoid().flatten(1)
    conf, idx = heat.max(1)
    iy, ix = idx // w, idx % w
    at = out[torch.arange(n, device=out.device), :, iy, ix]
    x = (ix + at[:, 1]) * STRIDE
    y = (iy + at[:, 2]) * STRIDE
    return conf, x, y, torch.atan2(at[:, 4], at[:, 3])


class PoseTracker:
    """Loads trained weights and finds the car in full-size camera frames."""

    def __init__(self, weights, device=None, threshold=0.3):
        import cv2
        self.cv2 = cv2
        self.device = device or ("cuda" if torch.cuda.is_available()
                                 else "mps" if torch.backends.mps.is_available() else "cpu")
        state = torch.load(weights, map_location=self.device, weights_only=True)
        self.net = PoseNet(state["head.weight"].shape[1]).to(self.device).eval()   # width from the file
        self.net.load_state_dict(state)
        self.threshold = threshold

    @torch.no_grad()
    def __call__(self, frame):
        """frame: full-size BGR image. Returns (x, y, heading, confidence) in full-size
        pixels, or None when the car is not seen."""
        h, w = frame.shape[:2]
        small = self.cv2.resize(frame, (w // HALF, h // HALF), interpolation=self.cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(small)).to(self.device).permute(2, 0, 1)[None].contiguous().float() / 255
        conf, px, py, heading = (v.item() for v in decode(self.net(x)))
        if conf < self.threshold:
            return None
        return px * HALF, py * HALF, heading, conf
