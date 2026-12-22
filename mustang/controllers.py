"""Controllers: each maps a perceived Scene to (steer, throttle).

steer is -1, 0 or +1; throttle is -1.0 .. 1.0.
"""
import numpy as np
import torch
from torch import nn

from .keys import down
from .vision import lookahead_error


class Teleop:
    """Arrow keys, and WASD too with letters=True. Used for manual driving and for recording
    demonstrations. Arrows only by default, so typing elsewhere does not drive the car."""

    def __init__(self, speed=0.5, letters=False):
        self.speed = speed
        self.keys = {k: (k, l) if letters else (k,) for k, l in
                     (("up", "w"), ("down", "s"), ("left", "a"), ("right", "d"))}

    def act(self, scene):
        k = self.keys
        steer = down(*k["right"]) - down(*k["left"])
        return steer, self.speed * (down(*k["up"]) - down(*k["down"]))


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
