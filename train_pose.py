"""Train the network that finds the car in a camera frame (mustang/posenet.py).

    python train_pose.py data/calib/auto_*/frames --test 1258 --out data/models/pose_net.pt

Each folder holds half-size frames and an index.csv (name, x, y, heading in
full-size pixels), as written by autocal.py. Folders whose path contains the
--test text are kept out of training and used to score the result, so the score
is for a session the network has not seen. Frames of the empty floor
(--empty) teach it to say "no car".

Everything, including the changes of light and colour applied to each batch,
runs on the GPU when there is one.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from mustang.posenet import HALF, STRIDE, PoseNet, decode

SMALL = (360, 640)          # frame size the network sees (rows, columns)
CROP_H, CROP_W = 320, 576


def load(folders):
    images, poses = [], []
    for folder in folders:
        folder = Path(folder)
        with open(folder / "index.csv") as f:
            for name, x, y, heading in csv.reader(f):
                if not x:        # the detector did not find the car; the car may still be there
                    continue
                img = cv2.imread(str(folder / name))
                if img is None:
                    continue
                if img.shape[:2] != SMALL:      # saved full-size: shrink to what the network sees
                    img = cv2.resize(img, SMALL[::-1], interpolation=cv2.INTER_AREA)
                images.append(img)
                poses.append((float(x) / HALF, float(y) / HALF, float(heading)))
    return np.stack(images), np.array(poses, np.float32)


def load_empty(paths, shape):
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            out.append(cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA))
    return np.stack(out) if out else np.zeros((0, *shape, 3), np.uint8)


def relight(x):
    """Random light and colour for each image in a batch (N x 3 x H x W, 0..1)."""
    n, dev = len(x), x.device
    r = lambda lo, hi, *s: torch.empty(n, *s, 1, 1, device=dev).uniform_(lo, hi)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * r(0.3, 1.5, 1)          # washed out ... vivid
    x = x * r(0.85, 1.15, 3)                        # white balance
    x = x * r(0.5, 1.5, 1)                          # exposure
    x = x.clamp(1e-4, 1) ** r(0.6, 1.6, 1)          # contrast curve
    x = x + torch.randn_like(x) * r(0.0, 0.03, 1)   # sensor noise
    blur = torch.rand(n, device=dev) < 0.3          # motion and focus blur
    if blur.any():
        x[blur] = nn.functional.avg_pool2d(x[blur], 3, 1, 1)
    return x.clamp(0, 1)


def batch(images, poses, idx, train):
    """Crop, flip and relight a batch; build the target maps."""
    dev = images.device
    x = images[idx]
    p = poses[idx].clone()
    n, h, w = x.shape[:3]
    if train:
        oy = torch.randint(0, h - CROP_H + 1, (1,)).item()
        ox = torch.randint(0, w - CROP_W + 1, (1,)).item()
        x = x[:, oy:oy + CROP_H, ox:ox + CROP_W]
        p[:, 0] -= ox
        p[:, 1] -= oy
        h, w = CROP_H, CROP_W
    # contiguous(): without it the tensor keeps the image's own memory layout, which runs the
    # dilated convolutions about seven times slower on the GPU.
    x = x.permute(0, 3, 1, 2).contiguous().float() / 255
    if train:
        flip = torch.rand(n, device=dev) < 0.5      # left-right
        x[flip] = x[flip].flip(3)
        p[flip, 0] = w - p[flip, 0]
        p[flip, 2] = math.pi - p[flip, 2]
        flip = torch.rand(n, device=dev) < 0.5      # up-down
        x[flip] = x[flip].flip(2)
        p[flip, 1] = h - p[flip, 1]
        p[flip, 2] = -p[flip, 2]
        x = relight(x)

    gh, gw = h // STRIDE, w // STRIDE
    cx, cy = p[:, 0] / STRIDE, p[:, 1] / STRIDE
    there = ~torch.isnan(cx) & (cx >= 0) & (cx < gw) & (cy >= 0) & (cy < gh)
    cx, cy = cx.nan_to_num(-99), cy.nan_to_num(-99)
    ys = torch.arange(gh, device=dev)[None, :, None]
    xs = torch.arange(gw, device=dev)[None, None, :]
    ix, iy = cx.floor().long(), cy.floor().long()
    heat = torch.exp(-((xs - ix[:, None, None]) ** 2 + (ys - iy[:, None, None]) ** 2) / (2 * 1.5 ** 2))
    heat = heat * there[:, None, None]
    target = torch.stack([cx - ix, cy - iy, torch.cos(p[:, 2]), torch.sin(p[:, 2])], 1)
    return x, heat, there, ix.clamp(0, gw - 1), iy.clamp(0, gh - 1), target.nan_to_num(0)


def loss_fn(out, heat, there, ix, iy, target):
    logit = out[:, 0]
    prob = logit.sigmoid().clamp(1e-4, 1 - 1e-4)
    peak = heat == 1
    pos = -((1 - prob) ** 2 * prob.log())[peak].sum()
    neg = -((1 - heat) ** 4 * prob ** 2 * (1 - prob).log())[~peak].sum()
    n = max(int(there.sum()), 1)
    at = out[torch.arange(len(out), device=out.device), 1:, iy, ix]
    reg = (nn.functional.l1_loss(at, target, reduction="none").sum(1) * there).sum()
    return (pos + neg + reg) / n


@torch.no_grad()
def score(net, images, poses, device):
    """Position error (full-size px) and heading error (degrees) on unseen frames."""
    net.eval()
    conf, ex, eh = [], [], []
    for i in range(0, len(images), 64):
        x = images[i:i + 64].to(device).permute(0, 3, 1, 2).contiguous().float() / 255
        with torch.autocast(device, enabled=device == "cuda"):
            out = net(x).float()
        c, px, py, hd = decode(out)
        p = poses[i:i + 64].to(device)
        conf.append(c)
        ex.append(torch.hypot(px - p[:, 0], py - p[:, 1]) * HALF)
        d = hd - p[:, 2]
        eh.append(torch.atan2(torch.sin(d), torch.cos(d)).abs().rad2deg())
    conf, ex, eh = (torch.cat(v).cpu().numpy() for v in (conf, ex, eh))
    return conf, ex, eh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--test", default=None, help="folders containing this text are held out")
    ap.add_argument("--empty", nargs="*", default=[], help="pictures of the floor without the car")
    ap.add_argument("--out", default="data/models/pose_net.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    held = [f for f in args.folders if args.test and args.test in f]
    kept = [f for f in args.folders if f not in held]
    images, poses = load(kept)
    empty = load_empty(args.empty, images.shape[1:3])
    print(f"training on {device}: {len(images)} frames with the car, {len(empty)} without")
    images = np.concatenate([images, empty])
    poses = np.concatenate([poses, np.full((len(empty), 3), np.nan, np.float32)])
    images, poses = torch.from_numpy(images).to(device), torch.from_numpy(poses).to(device)
    if held:
        ti, tp = load(held)
        ti, tp = torch.from_numpy(ti), torch.from_numpy(tp)   # scored from main memory, a batch at a time
        print(f"held out for scoring: {len(ti)} frames from {len(held)} folder(s)")

    net = PoseNet().to(device)
    steps = args.epochs * math.ceil(len(images) / args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    for epoch in range(args.epochs):
        net.train()
        total, began = 0.0, time.time()
        for idx in torch.randperm(len(images), device=device).split(args.batch):
            x, *targets = batch(images, poses, idx, train=True)
            with torch.autocast(device, enabled=device == "cuda"):
                out = net(x)
            loss = loss_fn(out.float(), *targets)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        line = f"epoch {epoch + 1}: loss {total / len(images):.3f}, {time.time() - began:.0f} s"
        if held and (epoch % 5 == 4 or epoch == args.epochs - 1):
            conf, ex, eh = score(net, ti, tp, device)
            found = conf >= 0.3
            line += (f" | unseen session: found {found.mean():.1%}, position median {np.median(ex[found]):.1f} px,"
                     f" 95% within {np.percentile(ex[found], 95):.1f} px, heading median {np.median(eh[found]):.1f} deg,"
                     f" 90% within {np.percentile(eh[found], 90):.1f} deg")
        print(line, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.cpu().state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
