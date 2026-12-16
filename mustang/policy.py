"""A small neural network policy: state features in, steering and throttle out.

Trained by imitating the sampling MPC planner (see train_policy.py).
"""
import numpy as np
import torch
from torch import nn

from .planner import STANDOFF
from .sim import N_PLAN_ACTIONS

N_OTHERS = 2
N_FEATURES = 8 + 3 * N_OTHERS


def features(state, target_name, world):
    """Everything is expressed in the car's own frame, so the policy is pose-invariant."""
    x, y, th, v = state
    c, s = np.cos(th), np.sin(th)

    def local(ox, oy):
        dx, dy = ox - x, oy - y
        return c * dx + s * dy, -s * dx + c * dy

    tx, ty, tr = world.objects[target_name]
    gx, gy = local(tx, ty)
    out = [gx, gy, np.hypot(gx, gy) - tr - STANDOFF, v]
    # Distance to the arena wall along the car's forward, backward, left and right directions.
    for dx, dy in ((c, s), (-c, -s), (-s, c), (s, -c)):
        rx = (world.width - x) / dx if dx > 1e-6 else (-x / dx if dx < -1e-6 else 9.0)
        ry = (world.height - y) / dy if dy > 1e-6 else (-y / dy if dy < -1e-6 else 9.0)
        out.append(min(rx, ry, 2.0))
    others = sorted(
        (np.hypot(ox - x, oy - y) - r, *local(ox, oy), r)
        for name, (ox, oy, r) in world.objects.items() if name != target_name
    )[:N_OTHERS]
    for _, ox, oy, r in others:
        out += [ox, oy, r]
    out += [2.0, 0.0, 0.0] * (N_OTHERS - len(others))
    return np.array(out, np.float32)


class Policy(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, N_PLAN_ACTIONS),
        )

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def act(self, state, target_name, world):
        x = torch.from_numpy(features(state, target_name, world))
        return int(self.net(x).argmax())
