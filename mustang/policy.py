"""A small neural network policy: state features in, steering and throttle out.

Trained by imitating the sampling MPC planner (see train_policy.py).
"""
import numpy as np
import torch
from torch import nn

from .planner import STANDOFF
from .sim import N_PLAN_ACTIONS, STOP

N_OTHERS = 2
N_SCENE = 8 + 3 * N_OTHERS + 4    # what the car sees
N_FEATURES = N_SCENE + STOP + 1    # plus which action it took last, one-hot


def features(state, target_name, world, last=STOP):
    """Everything is expressed in the car's own frame, so the policy is pose-invariant.

    last: the action taken on the previous tick, appended one-hot. Only a network built with
    memory=True reads it.
    """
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
    out += [x, y, c, s]   # where it is in the arena: the wall distances above do not pin that down
    out += [float(a == last) for a in range(STOP + 1)]
    return np.array(out, np.float32)


class Policy(nn.Module):
    def __init__(self, hidden=128, memory=False, layers=2):
        """memory=True also feeds the network its last action. Tried and not adopted: over four
        DAgger rounds of 120 episodes it reached 66% against 72% without, and started far worse
        (4% against 38% after one round) because the network learns to repeat itself."""
        super().__init__()
        self.inputs = N_FEATURES if memory else N_SCENE
        body = [nn.Linear(self.inputs, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            body += [nn.Linear(hidden, hidden), nn.ReLU()]
        self.net = nn.Sequential(*body, nn.Linear(hidden, N_PLAN_ACTIONS))

    def forward(self, x):
        return self.net(x[..., :self.inputs])

    @torch.no_grad()
    def act(self, state, target_name, world, last=STOP):
        x = torch.from_numpy(features(state, target_name, world, last))
        return int(self(x).argmax())
