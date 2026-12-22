"""Tests that need no hardware: packet format, perception on synthetic frames, training."""
import cv2
import numpy as np
import pytest
import torch

from mustang.controllers import DrivingNet, LineFollower
from mustang.protocol import LIGHT, packet, parse_status
from mustang.vision import perceive

TAPE, WOOD = (200, 90, 20), (90, 140, 190)  # BGR
BODY, BLACK, GLASS, YELLOW = (150, 70, 30), (20, 20, 20), (35, 30, 30), (0, 215, 255)


def floor(tape_x=None):
    """Hardwood-coloured floor with sensor noise and an optional vertical strip of blue tape."""
    rng = np.random.default_rng(0)
    img = np.clip(np.array(WOOD) + rng.integers(-6, 7, (720, 1280, 3)), 0, 255).astype(np.uint8)
    if tape_x is not None:
        cv2.line(img, (tape_x, 0), (tape_x, 719), TAPE, 18)
    return img


def draw_car(img, x, y, heading, scale=1.0):
    """The real car from above, 55 px long at scale 1: blue body, black hood with a yellow
    sticker across it, dark windows, black spoiler."""
    c, s = np.cos(heading) * scale, np.sin(heading) * scale

    def box(x0, x1, y0, y1, colour):  # car frame: +x is forward
        pts = [(x + c * u - s * v, y + s * u + c * v) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        cv2.fillConvexPoly(img, np.round(pts).astype(np.int32), colour)

    box(-27, 27, -12, 12, BODY)
    box(8, 27, -12, 12, BLACK)
    box(13, 21, -10, 10, YELLOW)
    box(-10, 6, -9, 9, GLASS)
    box(-27, -22, -12, 12, BLACK)
    return img


def frame_with_car(x, y, heading, tape_x):
    return draw_car(floor(tape_x), x, y, heading)


def turn(a, b):
    return abs(np.angle(np.exp(1j * (a - b))))


def test_packet_matches_frames_accepted_by_the_car():
    assert packet().hex() == "6680808080000099"
    assert packet(flags=LIGHT).hex() == "6680808080404099"
    with pytest.raises(ValueError):
        packet(steer=300)


def test_status_frame():
    assert parse_status(bytes.fromhex("5a3c004000a50000")) == {"battery": 60, "lights": True}
    assert parse_status(b"\x00") is None


@pytest.mark.parametrize("heading", [-np.pi / 2, 0.0, 2.0, -2.6])
@pytest.mark.parametrize("use_background", [False, True])
def test_pose_recovered_from_the_hood_sticker(heading, use_background):
    scene = perceive(frame_with_car(600, 400, heading, tape_x=100),
                     background=floor(tape_x=100) if use_background else None)
    assert scene.pose is not None
    assert abs(scene.pose.x - 600) < 5 and abs(scene.pose.y - 400) < 5
    assert turn(scene.pose.heading, heading) < 0.15


def test_car_found_while_sitting_on_the_tape():
    # The body is blue like the tape; subtracting the empty track separates them.
    scene = perceive(frame_with_car(640, 400, -np.pi / 2, tape_x=640), background=floor(tape_x=640))
    assert scene.pose is not None and abs(scene.pose.x - 640) < 5
    assert turn(scene.pose.heading, -np.pi / 2) < 0.15


def test_yellow_patch_with_no_car_around_it_is_ignored():
    img = floor(tape_x=100)
    cv2.rectangle(img, (500, 300), (520, 308), YELLOW, -1)
    assert perceive(img).pose is None
    # A yellow object that was added after the background was taken has no body behind it either.
    assert perceive(img, background=floor(tape_x=100)).pose is None


def test_the_car_is_not_mistaken_for_tape():
    scene = perceive(frame_with_car(600, 400, 0.0, tape_x=100))
    assert scene.tape[385:415, 585:615].sum() == 0


@pytest.mark.parametrize("offset, expected", [(-60, -1), (0, 0), (60, 1)])
def test_line_follower_steers_toward_tape(offset, expected):
    # Car drives "up" the image (heading -90 deg); tape is offset to its left or right.
    scene = perceive(frame_with_car(640, 400, -np.pi / 2, tape_x=640 + offset))
    steer, throttle = LineFollower().act(scene)
    assert steer == expected and throttle > 0


def test_no_car_means_no_motion():
    assert LineFollower().act(perceive(floor(tape_x=640))) == (0, 0.0)


def test_driving_net_shapes():
    steer, throttle = DrivingNet()(torch.zeros(2, 1, 64, 64))
    assert steer.shape == (2, 3) and throttle.shape == (2, 3)


def test_random_scene_terminates_when_objects_box_each_other_out():
    # Seed 42 places two objects that leave no legal spot for the third.
    from mustang.sim import random_scene

    world, start = random_scene(np.random.default_rng(42), ["red box", "shampoo bottle", "mug"])
    assert len(world.objects) == 3
