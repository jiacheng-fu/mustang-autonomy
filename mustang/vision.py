"""Perception from the overhead camera: tape track, car pose, and the car's-eye view.

Colours are HSV ranges (OpenCV: H 0-179, S and V 0-255). The defaults are
starting points and need tuning to the room's lighting with tune_colors.py.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Colors:
    tape: tuple = ((95, 80, 60), (125, 255, 255))     # blue painter's tape
    front: tuple = ((40, 80, 80), (80, 255, 255))     # green sticker, front of roof
    rear: tuple = ((140, 80, 80), (170, 255, 255))    # pink sticker, rear of roof


@dataclass
class Pose:
    x: float        # pixels
    y: float
    heading: float  # radians, image coordinates (y points down)


def mask(hsv, rng):
    return cv2.inRange(hsv, np.array(rng[0], np.uint8), np.array(rng[1], np.uint8))


def _blob(m, min_area):
    n, _, stats, centroids = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    return centroids[i] if stats[i, cv2.CC_STAT_AREA] >= min_area else None


def find_car(hsv, colors, min_area=12):
    """Car pose from the two roof stickers, or None if either is not visible."""
    front, rear = _blob(mask(hsv, colors.front), min_area), _blob(mask(hsv, colors.rear), min_area)
    if front is None or rear is None:
        return None
    (fx, fy), (rx, ry) = front, rear
    return Pose((fx + rx) / 2, (fy + ry) / 2, float(np.arctan2(fy - ry, fx - rx)))


def find_tape(hsv, colors):
    m = mask(hsv, colors.tape)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def car_view(tape, pose, size=64, span=260):
    """Tape mask as the car sees it: car at bottom centre, facing up.

    span is the side of the square of floor shown, in camera pixels. This is
    the neural network's input, so the policy does not depend on where in
    the arena the car is or which way it faces.
    """
    scale = size / span
    c, s = np.cos(pose.heading), np.sin(pose.heading)
    # Rotate so heading points up (-y), scale, and put the car at (size/2, size*0.85).
    a = scale * np.array([[-s, c], [-c, -s]])
    t = np.array([size / 2, size * 0.85]) - a @ np.array([pose.x, pose.y])
    return cv2.warpAffine(tape, np.hstack([a, t[:, None]]), (size, size), flags=cv2.INTER_AREA)


def lookahead_error(view):
    """Signed bearing (radians, + is right) to the tape ahead of the car, or None.

    Used by the classical line follower. Looks at a band ahead of the car
    in the car's-eye view and takes the centroid of the tape found there.
    """
    size = view.shape[0]
    band = view[int(size * 0.35):int(size * 0.65)]
    ys, xs = np.nonzero(band)
    if len(xs) < 4:
        return None
    dx = xs.mean() - size / 2
    dy = size * 0.85 - (ys.mean() + size * 0.35)
    return float(np.arctan2(dx, dy))


@dataclass
class Scene:
    pose: Pose | None
    tape: np.ndarray
    view: np.ndarray | None = field(default=None)


def perceive(frame, colors=Colors()):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    tape = find_tape(hsv, colors)
    pose = find_car(hsv, colors)
    return Scene(pose, tape, car_view(tape, pose) if pose else None)
