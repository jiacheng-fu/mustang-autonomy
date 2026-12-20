"""Train the driving network on recorded demonstrations (behaviour cloning).

    python train_bc.py data/run1 data/run2 --out data/models/driving_net.pt

Each run directory holds the log.npz written by `drive.py --record`.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mustang.controllers import DrivingNet


def load(dirs):
    views, actions = [], []
    for d in dirs:
        log = np.load(Path(d) / "log.npz")
        views.append(log["views"])
        actions.append(log["actions"])
    views, actions = np.concatenate(views), np.concatenate(actions)
    # A mirrored view with mirrored steering is an equally valid demonstration.
    views = np.concatenate([views, views[:, :, ::-1]])
    actions = np.concatenate([actions, actions * [-1, 1]])
    x = torch.from_numpy(views.copy()).float().div(255)[:, None]
    y = torch.from_numpy(actions + 1).long()  # -1,0,1 -> class 0,1,2
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="data/models/driving_net.pt")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    torch.manual_seed(0)

    x, y = load(args.runs)
    order = torch.randperm(len(x))
    split = int(0.9 * len(x))
    train, val = order[:split], order[split:]
    # NVIDIA GPU on the PC, Apple GPU on the Mac, otherwise CPU. The saved file is the same either way.
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"training on {device}, {len(x)} samples (mirrored copies included)")
    net = DrivingNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        net.train()
        for idx in train[torch.randperm(len(train))].split(256):
            steer, throttle = net(x[idx].to(device))
            target = y[idx].to(device)
            loss = nn.functional.cross_entropy(steer, target[:, 0]) + nn.functional.cross_entropy(throttle, target[:, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            steer, _ = net(x[val].to(device))
            acc = (steer.argmax(1).cpu() == y[val, 0]).float().mean().item()
        print(f"epoch {epoch + 1}: held-out steering accuracy {acc:.1%}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
