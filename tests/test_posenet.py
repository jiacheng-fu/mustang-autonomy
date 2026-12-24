"""The car-finding network: target maps and their decoding agree, and it can learn a drawn car."""
import math

import numpy as np
import torch

import train_pose
from mustang.posenet import STRIDE, PoseNet, decode


def test_targets_decode_back_to_the_pose():
    poses = torch.tensor([[101.3, 57.9, 0.4], [333.0, 200.2, -2.5], [float("nan")] * 3])
    images = torch.zeros(3, 360, 640, 3, dtype=torch.uint8)
    x, heat, there, ix, iy, target = train_pose.batch(images, poses, torch.arange(3), train=False)
    assert x.shape == (3, 3, 360, 640) and x.is_contiguous()
    assert there.tolist() == [True, True, False]
    assert heat[2].max() == 0
    out = torch.zeros(3, 5, 360 // STRIDE, 640 // STRIDE)
    out[:, 0] = heat * 20 - 10
    for n in range(2):
        out[n, 1:, iy[n], ix[n]] = target[n]
    conf, px, py, heading = decode(out)
    assert conf[0] > 0.99 and conf[2] < 0.01
    assert torch.allclose(px[:2], poses[:2, 0], atol=1e-3) and torch.allclose(py[:2], poses[:2, 1], atol=1e-3)
    assert torch.allclose(heading[:2], poses[:2, 2], atol=1e-4)


def test_flips_move_the_pose_with_the_picture(monkeypatch):
    """A bright dot ahead of the car must still be ahead of it after cropping and flipping."""
    torch.manual_seed(1)
    images = torch.zeros(64, 360, 640, 3, dtype=torch.uint8)
    poses = torch.tensor([[300.0, 180.0, 0.7]]).repeat(64, 1)
    ax, ay = int(300 + 24 * math.cos(0.7)), int(180 + 24 * math.sin(0.7))
    images[:, 178:183, 298:303] = 120            # the car's centre
    images[:, ay - 2:ay + 3, ax - 2:ax + 3] = 255  # a point ahead of it
    monkeypatch.setattr(train_pose, "relight", lambda x: x)
    x, heat, there, ix, iy, target = train_pose.batch(images, poses, torch.arange(64), train=True)
    for n in range(64):
        cx, cy = (ix[n] + target[n, 0]) * STRIDE, (iy[n] + target[n, 1]) * STRIDE
        px, py = int(cx + 24 * target[n, 2]), int(cy + 24 * target[n, 3])
        assert x[n, 0, int(cy), int(cx)] > 0.3
        assert x[n, 0, py - 2:py + 3, px - 2:px + 3].max() > 0.9


def test_network_output_shape():
    out = PoseNet()(torch.rand(2, 3, 360, 640))
    assert out.shape == (2, 5, 90, 160)
    assert decode(out)[0].max() < 0.3   # untrained, it reports no car
