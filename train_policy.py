"""Train the neural network policy by imitating the planner (behaviour cloning + DAgger).

Round 0 learns from episodes the planner drives. Each later round lets the
network drive, has the planner label every state the network visited, adds
those to the dataset and retrains. That teaches recovery from its own mistakes.

    python train_policy.py                  # car model fitted to real driving, if fit_sim.py has run
    python train_policy.py --params guess   # the original guesses
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mustang.episode import run_episode
from mustang.policy import Policy
from mustang.sim import CarParams, random_scene

NAMES = ["red box", "shampoo bottle", "mug"]


def _episode(job):
    """One episode in a worker process. The network travels as plain weights."""
    seed, weights, params, hidden, memory = job
    torch.set_num_threads(1)
    policy = None
    if weights is not None:
        policy = Policy(hidden, memory)
        policy.load_state_dict(weights)
    world, start = random_scene(np.random.default_rng(seed), NAMES, params)
    r = run_episode(world, start, NAMES[:2], params=params, policy=policy, seed=seed, label_with_teacher=True)
    return r["success"], r["reason"], [f for f, _ in r["data"]], [a for _, a in r["data"]]


def collect(pool, episodes, seed0, policy=None, params=CarParams(), hidden=128, memory=False):
    """Run episodes across the pool. Returns features, the planner's labels, success rate, failure reasons."""
    weights = None if policy is None else {k: v.clone() for k, v in policy.state_dict().items()}
    results = pool.map(_episode, [(seed0 + i, weights, params, hidden, memory) for i in range(episodes)])
    xs = [f for r in results for f in r[2]]
    ys = [a for r in results for a in r[3]]
    reasons = {}
    for ok, reason, _, _ in results:
        if not ok:
            reasons[reason] = reasons.get(reason, 0) + 1
    return np.array(xs), np.array(ys), sum(r[0] for r in results) / episodes, reasons


def fit(policy, x, y, epochs=30):
    x, y = torch.from_numpy(x), torch.from_numpy(y).long()
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(512):
            loss = nn.functional.cross_entropy(policy(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return (policy(x).argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--out", default="models/policy.pt")
    ap.add_argument("--params", choices=["fitted", "guess"], default="fitted",
                    help="car model: fitted to real driving (data/calib/sim_fit.json) or the first guesses")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--memory", action="store_true", help="also feed the network its last action")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    torch.manual_seed(0)
    params = CarParams.fitted() if args.params == "fitted" else CarParams()
    memory = args.memory
    print(f"car model: {params}\n{args.workers} worker processes; network {'with' if memory else 'without'} its last action")

    policy = Policy(args.hidden, memory)
    kw = dict(params=params, hidden=args.hidden, memory=memory)
    with Pool(args.workers) as pool:
        x, y, rate, _ = collect(pool, args.episodes, seed0=0, **kw)
        print(f"round 0: planner drove, success {rate:.0%}, {len(x)} samples", flush=True)
        for rnd in range(1, args.rounds + 1):
            acc = fit(policy, x, y)
            nx, ny, rate, why = collect(pool, args.episodes, seed0=rnd * 100_000, policy=policy, **kw)
            print(f"round {rnd}: label accuracy {acc:.0%}, network drove with success {rate:.0%} "
                  f"(failures: {why or 'none'}), +{len(nx)} samples", flush=True)
            x, y = np.concatenate([x, nx]), np.concatenate([y, ny])
        acc = fit(policy, x, y)
        print(f"final fit: label accuracy {acc:.0%} on {len(x)} samples")
        # Scored on scenes used for nothing else, with the final network.
        _, _, rate, why = collect(pool, args.episodes, seed0=9_000_000, policy=policy, **kw)
        print(f"final network on {args.episodes} new scenes: success {rate:.0%} (failures: {why or 'none'})")

    Path(args.out).parent.mkdir(exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
