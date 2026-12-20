"""Tests that need no hardware: packet format, perception on a synthetic frame, training."""
import cv2
import numpy as np
import pytest
import torch

from mustang.controllers import DrivingNet, LineFollower
from mustang.protocol import LIGHT, packet, parse_status
from mustang.vision import perceive

BLUE, GREEN, PINK = (200, 90, 20), (60, 200, 60), (180, 60, 230)  # BGR


def frame_with_car(x, y, heading, tape_x):
    """White floor, a vertical strip of blue tape, and a car marked by two stickers."""
    img = np.full((720, 1280, 3), 235, np.uint8)
    cv2.line(img, (tape_x, 0), (tape_x, 719), BLUE, 18)
    for sign, colour in ((1, GREEN), (-1, PINK)):
        cx, cy = x + sign * 20 * np.cos(heading), y + sign * 20 * np.sin(heading)
        cv2.circle(img, (int(cx), int(cy)), 8, colour, -1)
    return img


def test_packet_matches_frames_accepted_by_the_car():
    assert packet().hex() == "6680808080000099"
    assert packet(flags=LIGHT).hex() == "6680808080404099"
    with pytest.raises(ValueError):
        packet(steer=300)


def test_status_frame():
    assert parse_status(bytes.fromhex("5a3c004000a50000")) == {"battery": 60, "lights": True}
    assert parse_status(b"\x00") is None


@pytest.mark.parametrize("heading", [-np.pi / 2, 0.0, 2.0])
def test_pose_recovered(heading):
    scene = perceive(frame_with_car(600, 400, heading, tape_x=100))
    assert scene.pose is not None
    assert abs(scene.pose.x - 600) < 2 and abs(scene.pose.y - 400) < 2
    assert abs(np.angle(np.exp(1j * (scene.pose.heading - heading)))) < 0.1


@pytest.mark.parametrize("offset, expected", [(-60, -1), (0, 0), (60, 1)])
def test_line_follower_steers_toward_tape(offset, expected):
    # Car drives "up" the image (heading -90 deg); tape is offset to its left or right.
    scene = perceive(frame_with_car(640, 400, -np.pi / 2, tape_x=640 + offset))
    steer, throttle = LineFollower().act(scene)
    assert steer == expected and throttle > 0


def test_no_car_means_no_motion():
    img = np.full((720, 1280, 3), 235, np.uint8)
    assert LineFollower().act(perceive(img)) == (0, 0.0)


def test_driving_net_shapes():
    steer, throttle = DrivingNet()(torch.zeros(2, 1, 64, 64))
    assert steer.shape == (2, 3) and throttle.shape == (2, 3)


def test_random_scene_terminates_when_objects_box_each_other_out():
    # Seed 42 places two objects that leave no legal spot for the third.
    from mustang.sim import random_scene

    world, start = random_scene(np.random.default_rng(42), ["red box", "shampoo bottle", "mug"])
    assert len(world.objects) == 3
