"""The simulator, a planner and the episode runner on tensors: many scenes stepped at once.

mustang/sim.py steps one car in NumPy. Training the policy needs hundreds of thousands of
planned ticks, so here every scene is a row of a tensor and the whole batch advances together,
on a GPU when there is one.

The planner here is not the sampling one in planner.py. That one draws random plans and carries
its distribution from tick to tick, so the same state can get different actions on different
calls, and a network cannot learn a label that is not a function of its input. TreePlanner
scores every plan in a fixed tree (six actions at each of a few levels, the later levels held
longer), keeps nothing between calls, and returns the cost of the best plan behind each first
action. Same state, same answer.
"""
import numpy as np
import torch

from .planner import STANDOFF, horizon
from .policy import N_OTHERS
from .sim import DRIVE, N_PLAN_ACTIONS, STEER, STOP, random_scene

A = N_PLAN_ACTIONS


def step(s, steer, drive, p, dt):
    """sim.step on tensors. s [..., 4]; steer and drive broadcast against s[..., 0]."""
    x, y, th, v = s.unbind(-1)
    drive = drive.expand_as(v)
    if p.friction is not None:
        push = drive * (p.v_max / p.tau_v + p.friction)
        way = torch.where(v != 0, torch.sign(v), drive)
        vn = v + (push - way * p.friction - v / p.tau_v) * dt
        vn = torch.where((drive == 0) & (vn * v <= 0), torch.zeros_like(vn), vn)
    else:
        vn = v + (drive * p.v_max - v) * (dt / p.tau_v)
        if p.coast is not None:
            rolled = torch.sign(v) * (v.abs() - p.coast * dt).clamp(min=0)
            vn = torch.where(drive == 0, rolled, vn)
    th = th + vn / p.turn_radius * steer * dt
    return torch.stack([x + vn * torch.cos(th) * dt, y + vn * torch.sin(th) * dt, th, vn], -1)


class Scenes:
    """A batch of arenas: objects [N, M, 3] = x, y, radius, and start states [N, 4].

    The car visits object 0, then object 1.
    """

    def __init__(self, objects, starts, width=1.2, height=0.7):
        self.objects, self.starts = objects, starts
        self.width, self.height = width, height

    @classmethod
    def random(cls, n, seed0, names, params, device="cpu"):
        """The scenes sim.random_scene gives for seeds seed0 .. seed0 + n - 1."""
        objects, starts = [], []
        for i in range(n):
            world, start = random_scene(np.random.default_rng(seed0 + i), names, params)
            objects.append([world.objects[k] for k in names])
            starts.append(start)
        make = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=device)
        return cls(make(objects), make(starts), world.width, world.height)

    def clearance(self, x, y, objects, car_radius):
        """Signed distance from the car body to the nearest wall or object. x, y [N, C]; objects [N, M, 3]."""
        d = torch.minimum(torch.minimum(x, self.width - x), torch.minimum(y, self.height - y))
        for m in range(objects.shape[1]):
            o = objects[:, m, None]
            d = torch.minimum(d, torch.hypot(x - o[..., 0], y - o[..., 1]) - o[..., 2])
        return d - car_radius


def goal_error(x, y, target):
    """planner.goal_error on tensors. x, y [N, C]; target [N, 3]."""
    t = target[:, None]
    return (torch.hypot(x - t[..., 0], y - t[..., 1]) - t[..., 2] - STANDOFF).clamp(min=0)


def tree_levels(params, depth=5):
    """(ticks, ticks per simulated step) for each level: short and exact first, long and coarse later.

    The whole tree spans planner.horizon(params). Each level is about twice as long as the one
    before, and the later ones are simulated in bigger steps: they only have to say roughly
    where a plan ends up, and they hold nearly all of the tree's leaves.
    """
    total = horizon(params) / params.dt
    share = np.array([2.0 ** k for k in range(depth)])
    share = share / share.sum()
    levels = []
    for k, f in enumerate(share):
        coarse = min(4, 1 + k)
        steps = max(2, round(total * f / coarse))
        levels.append((steps, coarse))
    return levels


class TreePlanner:
    """Every plan in a fixed tree of actions, scored with the sampling planner's costs."""

    def __init__(self, params, scenes, levels=None, against=0.5):
        self.p, self.scenes, self.against = params, scenes, against
        self.levels = levels or tree_levels(params)
        dev = scenes.objects.device
        self.steer = torch.tensor(STEER[:A], dtype=torch.float32, device=dev)
        self.drive = torch.tensor(DRIVE[:A], dtype=torch.float32, device=dev)

    @torch.no_grad()
    def costs(self, state, target, objects):
        """Cost of the best plan starting with each action. state [N, 4], target [N, 3] -> [N, 6]."""
        p, n = self.p, len(state)
        s = state[:, None]                                    # [N, C, 4], C grows sixfold per level
        zero = state.new_zeros(n, 1)
        hit, near, off, back, turns = zero.bool(), zero, zero, zero, zero
        # A plan that reaches the target lets go of the throttle and must still roll to rest
        # without touching anything: the target's edge is 4 cm inside the line that counts as there.
        there = goal_error(s[..., 0], s[..., 1], target) == 0
        before = None
        ticks = 0
        for steps, coarse in self.levels:
            c = s.shape[1]
            grow = lambda t: t.repeat_interleave(A, 1)
            s, hit, near, off, back, turns = grow(s), grow(hit), grow(near), grow(off), grow(back), grow(turns)
            there = grow(there)
            steer = self.steer.repeat(c)[None]
            drive = self.drive.repeat(c)[None]
            if before is not None:
                turns = turns + 0.05 * (grow(before) != torch.arange(A, device=s.device).repeat(c)[None])
            before = torch.arange(A, device=s.device).repeat(c)[None]
            back = back + 0.3 * (drive < 0) * steps * coarse
            for _ in range(steps):
                s = step(s, steer, drive * ~there, p, p.dt * coarse)
                x, y = s[..., 0], s[..., 1]
                clear = self.scenes.clearance(x, y, objects, p.radius)
                hit = hit | (clear < 0)
                near = near + coarse * torch.exp(-clear.clamp(min=0) / 0.03)
                err = goal_error(x, y, target) * ~there
                off = off + coarse * err
                there = there | (err == 0)
            ticks += steps * coarse
        cost = 1000.0 * hit + (2.0 * near + 10.0 * off + back) / ticks + 30.0 * err + turns
        # Reversing against the way the car is rolling costs extra. Speed is part of the state,
        # so this gives the planner the staying power the sampling one gets from its memory.
        first = self.drive.repeat_interleave(cost.shape[1] // A)[None]
        cost = cost + self.against * (first * state[:, 3:4] < -0.005)
        return cost.view(n, A, -1).min(2).values


def features(state, target_i, scenes, objects):
    """policy.features (without the last action) on tensors. state [N, 4], target_i [N] -> [N, N_SCENE]."""
    x, y, th, v = state.unbind(-1)
    c, s = torch.cos(th), torch.sin(th)
    dx, dy = objects[..., 0] - x[:, None], objects[..., 1] - y[:, None]
    lx, ly = c[:, None] * dx + s[:, None] * dy, -s[:, None] * dx + c[:, None] * dy
    rows = torch.arange(len(state), device=state.device)
    gx, gy, tr = lx[rows, target_i], ly[rows, target_i], objects[rows, target_i, 2]
    out = [gx, gy, torch.hypot(gx, gy) - tr - STANDOFF, v]
    far = torch.full_like(x, 9.0)
    for ux, uy in ((c, s), (-c, -s), (-s, c), (s, -c)):
        rx = torch.where(ux > 1e-6, (scenes.width - x) / ux, torch.where(ux < -1e-6, -x / ux, far))
        ry = torch.where(uy > 1e-6, (scenes.height - y) / uy, torch.where(uy < -1e-6, -y / uy, far))
        out.append(torch.minimum(rx, ry).clamp(max=2.0))
    edge = torch.hypot(dx, dy) - objects[..., 2]
    edge[rows, target_i] = float("inf")
    order = edge.argsort(1)[:, :N_OTHERS]
    for k in range(N_OTHERS):
        j = order[:, k]
        out += [lx[rows, j], ly[rows, j], objects[rows, j, 2]]
    out += [x, y, c, s]
    return torch.stack(out, 1)


@torch.no_grad()
def run(scenes, params, policy=None, label=True, seed=0, noise=0.01, timeout_s=60.0, every=1, log=None):
    """Drive every scene at once. policy=None: the tree planner drives.

    With label, the planner's costs are recorded for the states visited (every `every`-th tick
    when a policy drives). Returns success [N] bool, reason (list of str), features and costs.
    """
    dev = scenes.objects.device
    n = len(scenes.starts)
    gen = torch.Generator(device=dev).manual_seed(seed)
    planner = TreePlanner(params, scenes) if policy is None or label else None
    steer_all = torch.tensor(STEER, dtype=torch.float32, device=dev)
    drive_all = torch.tensor(DRIVE, dtype=torch.float32, device=dev)

    state = scenes.starts.clone()
    pending = torch.full((n, params.delay_ticks), STOP, dtype=torch.long, device=dev)
    goal = torch.zeros(n, dtype=torch.long, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    won = torch.zeros(n, dtype=torch.bool, device=dev)
    crashed = torch.zeros(n, dtype=torch.bool, device=dev)
    xs, qs = [], []
    last_goal = 1                                           # object 0, then object 1

    for tick in range(int(timeout_s / params.dt)):
        idx = alive.nonzero()[:, 0]
        if len(idx) == 0:
            break
        obj = scenes.objects[idx]
        st = state[idx]
        g = goal[idx]
        rows = torch.arange(len(idx), device=dev)
        reached = goal_error(st[:, :1], st[:, 1:2], obj[rows, g])[:, 0] == 0
        g = g + reached
        goal[idx] = g
        done = g > last_goal
        won[idx[done]] = True
        alive[idx[done]] = False
        keep = ~done
        idx, obj, st, g, rows = idx[keep], obj[keep], st[keep], g[keep], rows[: int(keep.sum())]
        if len(idx) == 0:
            break

        seen = st                                           # where the car will be once queued actions land
        for d in range(params.delay_ticks):
            a = pending[idx, d]
            seen = step(seen, steer_all[a], drive_all[a], params, params.dt)
        want = policy is None or (label and tick % every == 0)
        q = planner.costs(seen, obj[rows, g], obj) if want else None
        if policy is None:
            action = q.argmin(1)
            if label:
                xs.append(features(seen, g, scenes, obj))
                qs.append(q)
        else:
            f = features(seen, g, scenes, obj)
            action = policy(f).argmax(1)
            if want:
                xs.append(f)
                qs.append(q)

        queue = torch.cat([pending[idx], action[:, None]], 1)
        now = queue[:, 0]
        pending[idx] = queue[:, 1:]
        st = step(st, steer_all[now], drive_all[now], params, params.dt)
        st[:, 2] += noise * torch.randn(len(idx), device=dev, generator=gen)
        st[:, 3] *= 1 + noise * torch.randn(len(idx), device=dev, generator=gen)
        state[idx] = st
        bad = scenes.clearance(st[:, :1], st[:, 1:2], obj, params.radius)[:, 0] < 0
        crashed[idx[bad]] = True
        alive[idx[bad]] = False
        if log and tick % 250 == 0:
            log(f"    tick {tick}: {int(alive.sum())} of {n} still driving")

    reason = ["ok" if w else "collision" if c else "timeout" for w, c in zip(won.tolist(), crashed.tolist())]
    cat = lambda parts, width: torch.cat(parts) if parts else torch.zeros(0, width, device=dev)
    return won, reason, cat(xs, 0), cat(qs, A)
