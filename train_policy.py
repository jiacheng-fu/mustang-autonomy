"""Train the neural network policy by imitating a planner (DAgger), with every scene on the GPU at once.

Round 0 learns from episodes the planner drives. Each later round lets the network drive, has
the planner score every state the network visited, adds those to the dataset and retrains. That
teaches recovery from its own mistakes.

The teacher is the tree planner in mustang/batchsim.py, not the sampling one: it gives the same
costs for the same state every time, and the network is trained on the costs of all six actions,
so two actions that are nearly as good as each other are both acceptable answers.

    python train_policy.py                  # car model fitted to real driving, if fit_sim.py has run
    python train_policy.py --params guess   # the original guesses
"""
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from mustang import batchsim
from mustang.policy import Policy
from mustang.sim import CarParams

NAMES = ["red box", "shampoo bottle", "mug"]
TEMPERATURE = 0.3   # in planner cost: an action this much worse than the best gets about a third of its weight


def targets(q):
    """Planner costs [N, 6] -> how much of the answer each action deserves."""
    return torch.softmax(-(q - q.min(1, keepdim=True).values).clamp(max=50.0) / TEMPERATURE, 1)


def mirror(x, q, height=0.7):
    """The same states seen in a mirror: left and right swap, and so do the left and right actions.

    The car and the arena are symmetric, so this doubles the data for nothing. Feature order is
    the one in policy.features.
    """
    m = x.clone()
    m[:, [1, 9, 12, 17]] *= -1            # sideways offsets of the target and the two others; sin of heading
    m[:, [6, 7]] = x[:, [7, 6]]           # wall distance to the left and to the right
    m[:, 15] = height - x[:, 15]
    return m, q[:, [2, 1, 0, 5, 4, 3]]


def fit(policy, x, q, epochs=30, batch=8192, lr=2e-3, crash_weight=3.0):
    """Train on the device the data is on. Returns agreement with the planner's best action and
    the mean extra cost of the network's choice (crashing plans count as 5)."""
    mx, mq = mirror(x, q)
    x, q = torch.cat([x, mx]), torch.cat([q, mq])
    y = targets(q)
    crash = (q > 500).float()
    steps = epochs * (len(x) // batch + 1)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    policy.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device).split(batch):
            logp = torch.log_softmax(policy(x[idx]), 1)
            # Besides matching the planner, put no weight on an action whose every plan crashes.
            loss = -(y[idx] * logp).sum(1).mean() + crash_weight * (crash[idx] * logp.exp()).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    policy.eval()
    return agreement(policy, x, q)


@torch.no_grad()
def agreement(policy, x, q):
    pick = torch.cat([policy(part).argmax(1) for part in x.split(65536)])
    best = q.min(1).values
    extra = (q.gather(1, pick[:, None])[:, 0] - best).clamp(max=5.0)
    return (pick == q.argmin(1)).float().mean().item(), extra.mean().item()


def drive(n, seed0, params, device, policy=None, label=True, every=1, timeout_s=60.0):
    scenes = batchsim.Scenes.random(n, seed0, NAMES, params, device)
    won, reason, x, q = batchsim.run(scenes, params, policy=policy, label=label, seed=seed0, every=every,
                                     timeout_s=timeout_s)
    why = {k: reason.count(k) for k in ("collision", "timeout") if k in reason}
    return x, q, won.float().mean().item(), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=2048, help="scenes driven at once in each round")
    ap.add_argument("--every", type=int, default=3,
                    help="when the network drives, the planner scores every this-many-th tick: neighbouring "
                         "ticks are nearly the same state, and new scenes teach more")
    ap.add_argument("--limit", type=float, default=30.0, help="seconds per episode while collecting data")
    ap.add_argument("--test", type=int, default=2000, help="new scenes for the final score")
    ap.add_argument("--out", default="data/models/policy.pt")
    ap.add_argument("--params", choices=["fitted", "guess"], default="fitted",
                    help="car model: fitted to real driving (data/calib/sim_fit.json) or the first guesses")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    params = CarParams.fitted() if args.params == "fitted" else CarParams()
    dev = args.device
    print(f"car model: {params}\ndevice: {dev}; {args.episodes} scenes at once; "
          f"planner tree {batchsim.tree_levels(params)}", flush=True)

    def new_policy():
        return Policy(args.hidden, layers=args.layers).to(dev)

    t = time.time()
    x, q, rate, why = drive(args.episodes, 0, params, dev, timeout_s=args.limit)
    print(f"round 0: planner drove, success {rate:.1%} (failures: {why or 'none'}), "
          f"{len(x)} samples, {time.time() - t:.0f} s", flush=True)
    for rnd in range(1, args.rounds + 1):
        t = time.time()
        policy = new_policy()
        agree, extra = fit(policy, x, q)
        nx, nq, rate, why = drive(args.episodes, rnd * 100_000, params, dev, policy=policy,
                                  every=args.every, timeout_s=args.limit)
        print(f"round {rnd}: picks the planner's action {agree:.0%}, extra cost {extra:.3f}; network drove "
              f"with success {rate:.1%} (failures: {why or 'none'}), +{len(nx)} samples, {time.time() - t:.0f} s",
              flush=True)
        x, q = torch.cat([x, nx]), torch.cat([q, nq])
    policy = new_policy()
    agree, extra = fit(policy, x, q)
    print(f"final fit: picks the planner's action {agree:.0%}, extra cost {extra:.3f}, on {len(x)} samples")

    # Scored on scenes used for nothing else. No planner runs here, so this is quick.
    _, _, rate, why = drive(args.test, 9_000_000, params, dev, policy=policy, label=False)
    print(f"final network on {args.test} new scenes: success {rate:.1%} (failures: {why or 'none'})")
    _, _, prate, pwhy = drive(min(args.test, args.episodes), 9_000_000, params, dev)
    print(f"planner on the first {min(args.test, args.episodes)} of them: success {prate:.1%} (failures: {pwhy or 'none'})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in policy.state_dict().items()}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
