"""Train the neural network policy by imitating the planner (behaviour cloning + DAgger).

Round 0 learns from episodes the planner drives. Each later round lets the
network drive, has the planner label every state the network visited, adds
those to the dataset and retrains. That teaches recovery from its own mistakes.

    python train_policy.py                  # car model fitted to real driving, if fit_sim.py has run
    python train_policy.py --params guess   # the original guesses
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mustang.episode import run_episode
from mustang.policy import Policy
from mustang.sim import CarParams, random_scene

NAMES = ["red box", "shampoo bottle", "mug"]


def collect(episodes, seed0, policy=None, params=CarParams()):
    xs, ys, wins = [], [], 0
    for i in range(episodes):
        world, start = random_scene(np.random.default_rng(seed0 + i), NAMES, params)
        r = run_episode(world, start, NAMES[:2], params=params, policy=policy, seed=seed0 + i,
                        label_with_teacher=True)
        wins += r["success"]
        xs += [f for f, _ in r["data"]]
        ys += [a for _, a in r["data"]]
    return np.array(xs), np.array(ys), wins / episodes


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
    args = ap.parse_args()
    torch.manual_seed(0)
    params = CarParams.fitted() if args.params == "fitted" else CarParams()
    print(f"car model: {params}")

    policy = Policy()
    x, y, rate = collect(args.episodes, seed0=0, params=params)
    print(f"round 0: planner drove, success {rate:.0%}, {len(x)} samples")
    for rnd in range(1, args.rounds + 1):
        acc = fit(policy, x, y)
        nx, ny, rate = collect(args.episodes, seed0=rnd * 100_000, policy=policy, params=params)
        print(f"round {rnd}: label accuracy {acc:.0%}, network drove with success {rate:.0%}, +{len(nx)} samples")
        x, y = np.concatenate([x, nx]), np.concatenate([y, ny])
    acc = fit(policy, x, y)
    print(f"final fit: label accuracy {acc:.0%} on {len(x)} samples")

    Path(args.out).parent.mkdir(exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
