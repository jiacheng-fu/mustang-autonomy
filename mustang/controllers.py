"""Controllers: each maps a perceived Scene to (steer, throttle).

steer is -1, 0 or +1; throttle is -1.0 .. 1.0.
"""
import ctypes

import numpy as np
import torch
from torch import nn

from .vision import lookahead_error


class Teleop:
    """WASD / arrow keys. Used for manual driving and for recording demonstrations."""

    KEYS = {"fwd": (0x57, 0x26), "rev": (0x53, 0x28), "left": (0x41, 0x25), "right": (0x44, 0x27)}

    def __init__(self, speed=0.5):
        self.speed = speed
        self._user32 = ctypes.windll.user32

    def _down(self, name):
        return any(self._user32.GetAsyncKeyState(k) & 0x8000 for k in self.KEYS[name])

    def act(self, scene):
        steer = self._down("right") - self._down("left")
        return steer, self.speed * (self._down("fwd") - self._down("rev"))


class LineFollower:
    """Classical baseline: steer toward the tape ahead, bang-bang with a deadband."""

    def __init__(self, speed=0.5, deadband=0.12):
        self.speed, self.deadband = speed, deadband

    def act(self, scene):
        if scene.view is None:
            return 0, 0.0
        err = lookahead_error(scene.view)
        if err is None:
            return 0, 0.0
        return (0 if abs(err) < self.deadband else int(np.sign(err))), self.speed


class DrivingNet(nn.Module):
    """Small CNN: 64x64 car's-eye tape mask in, steering class and throttle class out."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(64 * 16, 128), nn.ReLU(),
        )
        self.steer = nn.Linear(128, 3)     # left, straight, right
        self.throttle = nn.Linear(128, 3)  # reverse, stop, forward

    def forward(self, x):
        h = self.features(x)
        return self.steer(h), self.throttle(h)


class NeuralPolicy:
    """Drives with a trained DrivingNet (see train_bc.py)."""

    def __init__(self, weights, speed=0.5):
        self.net = DrivingNet()
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval()
        self.speed = speed

    @torch.no_grad()
    def act(self, scene):
        if scene.view is None:
            return 0, 0.0
        x = torch.from_numpy(scene.view).float().div(255)[None, None]
        steer, throttle = self.net(x)
        return int(steer.argmax()) - 1, self.speed * (int(throttle.argmax()) - 1)
