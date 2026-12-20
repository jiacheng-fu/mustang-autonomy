"""Kinematic simulator for the car: three-position steering, speed lag, actuation delay.

Parameters are initial estimates, not yet identified from real driving logs.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CarParams:
    dt: float = 0.04           # control period (s), matches the BLE packet rate
    v_max: float = 0.5         # speed cap (m/s)
    tau_v: float = 0.15        # first-order speed response (s)
    turn_radius: float = 0.25  # at full lock (m); steering has no in-between
    delay_ticks: int = 3       # camera + BLE latency, in control periods
    radius: float = 0.06       # collision radius of the car (m)


# Discrete action set: index -> (steer, drive). Steering is left/centre/right only.
STEER = np.array([-1, 0, 1, -1, 0, 1, 0])
DRIVE = np.array([1, 1, 1, -1, -1, -1, 0])
N_PLAN_ACTIONS = 6
STOP = 6


def step(state, action, p):
    """Advance state(s) [..., 4] = x, y, heading, speed by one tick."""
    x, y, th, v = np.moveaxis(state, -1, 0)
    v = v + (DRIVE[action] * p.v_max - v) * (p.dt / p.tau_v)
    th = th + v / p.turn_radius * STEER[action] * p.dt
    x = x + v * np.cos(th) * p.dt
    y = y + v * np.sin(th) * p.dt
    return np.stack([x, y, th, v], -1)


@dataclass
class World:
    width: float = 1.2
    height: float = 0.7
    objects: dict = field(default_factory=dict)  # name -> (x, y, radius)

    def clearance(self, xy, car_radius):
        """Signed distance from the car body to the nearest object or wall."""
        x, y = xy[..., 0], xy[..., 1]
        d = np.minimum.reduce([x, self.width - x, y, self.height - y]) - car_radius
        for ox, oy, r in self.objects.values():
            d = np.minimum(d, np.hypot(x - ox, y - oy) - r - car_radius)
        return d


class Plant:
    """The 'real' car in simulation: delayed actions plus process noise."""

    def __init__(self, state, params, seed=0, noise=0.01):
        self.state = np.asarray(state, float).copy()
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.pending = deque([STOP] * params.delay_ticks)

    def apply(self, action):
        self.pending.append(action)
        self.state = step(self.state, self.pending.popleft(), self.p)
        self.state[2] += self.rng.normal(0, self.noise)
        self.state[3] *= 1 + self.rng.normal(0, self.noise)
        return self.state

    def predicted(self):
        """Latency compensation: the state once in-flight actions have landed."""
        s = self.state
        for a in self.pending:
            s = step(s, a, self.p)
        return s


def random_scene(rng, names, params=CarParams()):
    """Random objects and a start pose with minimum separations."""
    world = World()
    tries = 0
    while len(world.objects) < len(names):
        tries += 1
        if tries > 200:  # the objects placed so far leave no room for the next: start over
            world.objects.clear()
            tries = 0
        x = rng.uniform(0.15, world.width - 0.15)
        y = rng.uniform(0.15, world.height - 0.15)
        if all(np.hypot(x - ox, y - oy) > 0.32 for ox, oy, _ in world.objects.values()):
            world.objects[names[len(world.objects)]] = (x, y, rng.uniform(0.03, 0.06))
    while True:
        start = np.array([rng.uniform(0.15, world.width - 0.15),
                          rng.uniform(0.15, world.height - 0.15),
                          rng.uniform(-np.pi, np.pi), 0.0])
        if world.clearance(start[:2], params.radius) > 0.08:
            return world, start
