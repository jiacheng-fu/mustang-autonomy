"""Where the car may drive, in camera pixels, and the paths its commands trace.

The allowed area is a polygon in the image that the car's leading bumper must
stay inside. It is specific to one room and one camera placement, so it lives
in `arena.json` next to `vision.json` and is not committed. Without one, the
whole frame less a margin is allowed.

Paths are in image pixels with y pointing down, so a heading that increases
turns the car clockwise on screen: steer +1 (full right) does that going
forward. Steering is three-position, so every path is a straight line or an
arc of the full-lock radius.
"""
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np

ARENA = Path(__file__).parent.parent / "arena.json"


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Arena:
    def __init__(self, polygon, size=(1280, 720), radius=120.0, look=40.0):
        """polygon: [(x, y), ...] in pixels; size: (width, height) of the camera frame;
        radius: full-lock turning radius in pixels (per side in .radii, measured later);
        look: how far the leading bumper is ahead of the tracked point, in pixels."""
        self.polygon = np.asarray(polygon, np.int32)
        self.size = size
        self.look = float(look)
        self.radii = {-1: float(radius), 1: float(radius)}
        w, h = size
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [self.polygon], 255)
        self._room = (cv2.distanceTransform(inside, cv2.DIST_L2, 5)
                      - cv2.distanceTransform(255 - inside, cv2.DIST_L2, 5))
        cy, cx = np.unravel_index(np.argmax(self._room), self._room.shape)
        self.centre = (float(cx), float(cy))  # the point with the most room around it

    @classmethod
    def load(cls, path=ARENA, size=(1280, 720), margin=110):
        path = Path(path)
        if path.exists():
            d = json.loads(path.read_text())
            return cls(d["allowed"], tuple(d.get("size", size)), d.get("radius", 120.0), d.get("look", 40.0))
        w, h = size
        return cls([(margin, margin), (w - margin, margin), (w - margin, h - margin), (margin, h - margin)], size)

    def with_obstacles(self, discs, pad=0.0):
        """A copy of this area with things standing in it cut out. discs: (x, y, radius) in
        pixels; the bumper is kept `pad` pixels clear of each."""
        other = copy.copy(self)
        other.radii = dict(self.radii)
        w, h = self.size
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        room = self._room.copy()
        for x, y, r in discs:
            room = np.minimum(room, np.hypot(xs - x, ys - y) - r - pad)
        other._room = room
        cy, cx = np.unravel_index(np.argmax(room), room.shape)
        other.centre = (float(cx), float(cy))
        return other

    def room(self, x, y):
        """Signed distance in pixels from the edge of the allowed area, positive inside.
        Takes arrays; points off the frame count as further outside."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        w, h = self.size
        xc, yc = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        return self._room[np.rint(yc).astype(int), np.rint(xc).astype(int)] - np.hypot(x - xc, y - yc)

    def arc(self, x, y, heading, steer, d, length, n=12):
        """Points (x, y, heading) along `length` pixels of travel on a constant command.
        steer is -1, 0 or +1; d is +1 forward, -1 reversing."""
        s = np.linspace(0.0, max(length, 0.0), n)
        if steer:
            r = self.radii[steer]
            ph = heading + d * steer * s / r
            ox = x + r * math.cos(heading + steer * math.pi / 2)
            oy = y + r * math.sin(heading + steer * math.pi / 2)
            return ox - r * np.cos(ph + steer * math.pi / 2), oy - r * np.sin(ph + steer * math.pi / 2), ph
        return x + d * s * math.cos(heading), y + d * s * math.sin(heading), np.full(n, float(heading))

    def feasible(self, x, y, heading, steer, d, length, margin=0.0):
        """Whether the leading bumper (in the direction of travel) stays `margin` pixels inside
        along `length` pixels of this command's path. A car whose bumper is already outside may
        still make moves that bring it back: never further out, and clearly further in by the end.
        (Allowing "no further out than now, give or take" let it creep out a little at every
        check, since every check starts from wherever the last one left it.)"""
        px, py, ph = self.arc(x, y, heading, steer, d, length)
        r = self.room(px + d * self.look * np.cos(ph), py + d * self.look * np.sin(ph)) - margin
        if r[0] >= 0:
            return bool(r.min() >= 0)
        return bool(r.min() >= r[0] - 0.5 and r[-1] >= min(0.0, r[0] + 0.25 * length))

    def straight_clear(self, x, y, heading, d, length=1200.0, step=10.0):
        """Pixels of straight travel (d = +1 ahead, -1 behind) before the bumper leaves the area.
        x, y, heading: arrays of shape (n, 1)."""
        s = np.arange(0.0, length, step)[None, :]
        bad = self.room(x + d * (s + self.look) * np.cos(heading), y + d * (s + self.look) * np.sin(heading)) < 0
        first = np.where(bad.any(axis=1), bad.argmax(axis=1), bad.shape[1] - 1)
        return s[0][first]

    def tape_guide(self, margin=40.0, step=20):
        """Where to lay the tape: (cx, cy, a, b), the axis-aligned ellipse inside the allowed
        area and `margin` px clear of its edge whose tightest bend (radius b^2/a) is gentlest.
        In image pixels: under a tilted camera a floor circle looks a little egg-shaped, which
        is close enough for a guide."""
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        c, s = np.cos(t), np.sin(t)
        best, best_r = None, 0.0
        ys, xs = np.nonzero(self._room > margin)
        if not len(xs):
            return None
        for cy in range(int(ys.min()), int(ys.max()) + 1, step):
            for cx in range(int(xs.min()), int(xs.max()) + 1, step):
                # The ellipse holds a disc of its minor radius, which bounds its tightest bend.
                if self._room[cy, cx] - margin <= best_r:
                    continue
                for k in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4):  # b / a
                    lo, hi = 0.0, 800.0
                    for _ in range(9):
                        a = (lo + hi) / 2
                        if self.room(cx + a * c, cy + a * k * s).min() >= margin:
                            lo = a
                        else:
                            hi = a
                    a, b = lo, lo * k
                    bend = min(a, b) ** 2 / max(a, b) if a > 0 else 0.0
                    if bend > best_r:
                        best, best_r = (cx, cy, a, b), bend
        return best

    def draw(self, frame, gain=1.0):
        """The frame with the allowed area and its roomiest point drawn on it."""
        img = np.clip(frame.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        cv2.polylines(img, [self.polygon], True, (0, 255, 0), 3)
        cx, cy = (int(c) for c in self.centre)
        cv2.circle(img, (cx, cy), 10, (0, 255, 255), 3)
        cv2.circle(img, (cx, cy), int(self._room[cy, cx]), (0, 255, 255), 1)
        return img
