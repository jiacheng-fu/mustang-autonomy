"""Sampling-based model-predictive control (MPPI-style) over discrete actions.

The car cannot steer proportionally, so instead of perturbing a continuous
control sequence the planner keeps a categorical distribution over the six
(steer, direction) actions for each block of the horizon, samples rollouts
from it, and reweights it by exponentiated cost.
"""
import numpy as np

from .sim import DRIVE, N_PLAN_ACTIONS, STOP, step

STANDOFF = 0.10  # a target counts as reached within this distance of its edge (m)


def goal_error(xy, target):
    tx, ty, tr = target
    return np.maximum(np.hypot(xy[..., 0] - tx, xy[..., 1] - ty) - tr - STANDOFF, 0)


def horizon(params):
    """How far ahead to plan (s): about three U-turns at full lock, and never under 3.2 s.

    Turning round is the slowest thing the car does, and a plan too short to contain one gets
    stuck circling. Measured on cars fitted to real driving, with a 60 s limit to visit two
    objects: a car that makes a U-turn in 1.1 s reached both in 9 of 30 scenes looking 1.9 s
    ahead and in 30 of 30 at 3.2 s; a slower one (2.1 s per U-turn) in 43 of 60 at 5.4 s, 56 at
    6.3 s and 60 of 60 at 7.4 s.
    """
    u_turn = np.pi * params.turn_radius / params.v_max
    return max(3.2, 2.0 * params.tau_v, 3.3 * u_turn)


class SamplingMPC:
    def __init__(self, params, world, samples=512, blocks=8, block_len=None,
                 temperature=0.3, seed=0):
        if block_len is None:
            block_len = max(5, round(horizon(params) / (blocks * params.dt)))
        self.p, self.world = params, world
        self.K, self.B, self.L = samples, blocks, block_len
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.probs = np.full((blocks, N_PLAN_ACTIONS), 1 / N_PLAN_ACTIONS)
        self.last = STOP
        self.tick = 0
        self.paths = None

    def reset(self):
        self.probs[:] = 1 / N_PLAN_ACTIONS

    def act(self, state, target):
        """Pick an action for a (latency-compensated) state."""
        cdf = self.probs.cumsum(1)
        blocks = (self.rng.random((self.K, self.B, 1)) > cdf).sum(-1).clip(0, N_PLAN_ACTIONS - 1)
        if self.last != STOP:
            blocks[0] = self.last  # always evaluate "keep doing the same thing"
        actions = np.repeat(blocks, self.L, axis=1)

        s = np.broadcast_to(state, (self.K, 4)).copy()
        path = np.empty((self.K, self.B * self.L, 2))
        for t in range(actions.shape[1]):
            s = step(s, actions[:, t], self.p)
            path[:, t] = s[:, :2]

        clear = self.world.clearance(path, self.p.radius)
        err = goal_error(path, target)
        cost = (
            1000.0 * (clear < 0).any(1)
            + 2.0 * np.exp(-clear.clip(0) / 0.03).mean(1)
            + 10.0 * err.mean(1)
            + 30.0 * err[:, -1]
            + 0.3 * (DRIVE[blocks] < 0).mean(1)
            + 0.05 * (np.diff(blocks, axis=1) != 0).sum(1)
            + 0.05 * (blocks[:, 0] != self.last)
        )

        w = np.exp(-(cost - cost.min()) / self.temperature)
        w /= w.sum()
        freq = np.stack([(w[:, None] * (blocks == a)).sum(0) for a in range(N_PLAN_ACTIONS)], 1)
        self.probs = 0.5 * self.probs + 0.5 * freq
        self.probs = (self.probs + 0.03) / (self.probs + 0.03).sum(1, keepdims=True)

        action = int(blocks[cost.argmin(), 0])
        self.paths = path[np.argsort(cost)[:40]]
        self.tick += 1
        if self.tick % self.L == 0:  # receding horizon: shift the plan one block
            self.probs = np.vstack([self.probs[1:], np.full((1, N_PLAN_ACTIONS), 1 / N_PLAN_ACTIONS)])
        return action


def parse_command(text, names):
    """Placeholder language layer: object names in the order they are mentioned.

    To be replaced by a local LLM planner and an open-vocabulary detector.
    """
    text = text.lower()
    hits = sorted((text.find(n), n) for n in names if n in text)
    return [n for _, n in hits]
