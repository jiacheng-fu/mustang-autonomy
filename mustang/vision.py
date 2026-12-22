"""Perception from the overhead camera: tape track, car pose, and the car's-eye view.

Colours are HSV ranges (OpenCV: H 0-179, S and V 0-255). The defaults are
starting points for a hardwood floor and have not been tuned on a real
camera. `python capture.py check` shows what they find; tuned values are
saved to vision.json, which is specific to one room and is not committed.

The car carries one marker: a yellow rectangular sticker across the hood,
long side wheel to wheel. That gives the front of the car. A light grey cloth
taped over the roof behind it makes the whole top stand out from the floor.
With an empty-track frame, the heading is the long axis of that top, pointed
towards the sticker; without one, it comes from the sticker's shape and from
where the rest of the car lies relative to it.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

CONFIG = Path(__file__).parent.parent / "vision.json"
BACKGROUND = Path(__file__).parent.parent / "data" / "frames" / "background.png"


@dataclass
class Colors:
    tape: tuple = ((95, 80, 60), (125, 255, 255))      # blue painter's tape
    marker: tuple = ((20, 120, 140), (35, 255, 255))   # yellow hood sticker
    dark_v: int = 70      # V below this counts as the car's black parts (no-background mode)
    car_len: float = 55.0  # length of the car in camera pixels (it is about 11 cm long)
    marker_ahead: float = 0.3  # how far the sticker's centre is ahead of the car's, in car lengths
    diff: int = 35        # how far a pixel must differ from the empty-track frame to count as changed
    px_per_m: float | None = None  # camera pixels per metre of floor, once measured
    camera: int = 0       # which camera is the overhead webcam (capture.py list)
    cam_height_m: float | None = None  # camera above the floor, from capture.py carscale
    cam_tilt_deg: float | None = None  # how far the camera is from looking straight down
    marker_height_m: float = 0.022     # the hood sticker's height above the floor
    marker_min: float = 0.01  # smallest yellow blob taken for the sticker, as a fraction of car_len squared
    need_top: bool = False  # with an empty-track frame, accept a sticker only inside a car-sized patch
                            # of strong change (the car's top); rejects yellow specks on hands, feet and
                            # furniture. Needs a roof that stands out from the floor.

    @classmethod
    def load(cls, path=CONFIG):
        """Tuned values from vision.json if it exists, else the defaults."""
        path = Path(path)
        return cls(**json.loads(path.read_text())) if path.exists() else cls()

    def save(self, path=CONFIG):
        Path(path).write_text(json.dumps(asdict(self), indent=2))


def load_background(path=BACKGROUND, frame=None):
    """The saved frame of the empty track (capture.py background), or None.

    Given a live frame, returns whichever saved frame beside it (background*.png:
    one for daylight, one for the lamp at night, ...) matches it best."""
    path = Path(path)
    if frame is None:
        return cv2.imread(str(path)) if path.exists() else None
    best, best_score = None, 2.0
    for p in sorted(path.parent.glob(f"{path.stem}*{path.suffix}")):
        image = cv2.imread(str(p))
        if image is None or image.shape != frame.shape:
            continue
        score = float((cv2.absdiff(image[::4, ::4], frame[::4, ::4]).max(axis=2) > 18).mean())
        if score < best_score:
            best, best_score = image, score
    return best


class Background:
    """The empty-track frame, kept current while the camera runs.

    A saved frame goes stale as the light changes (sun, clouds, day and night) and
    as the camera's auto-exposure drifts. Every few frames, pixels that look like
    the floor blend slowly towards the live frame, and pixels that have looked
    different for `absorb_s` seconds are replaced outright (a lamp switched on, a
    bag put down, a person who walked off). Nothing near the car is touched; while
    the car is not recognised, nothing near anything yellow either (it may be the
    sticker), so a parked car never fades into the floor.

    Given the first live frame, it starts from that frame everywhere except around
    yellow things, so the saved frame only matters for the floor under the car,
    and only until the car has moved off it.
    """

    def __init__(self, image, colors, frame=None, rate=0.05, every=10, absorb_s=8.0, fps=30.0):
        self.colors, self.rate, self.every = colors, rate, every
        self.absorb = max(1, round(absorb_s * fps / every))
        self.acc = image.astype(np.float32)
        self.count = np.zeros(image.shape[:2], np.uint16)
        self.n, self.changed = 0, 0.0
        if frame is not None:
            free = self.protected(frame) == 0
            self.acc[free] = frame[free]
        self.image = cv2.convertScaleAbs(self.acc)

    def protected(self, frame, pose=None):
        """255 within a car length of the car, or, with no pose, of any sticker-sized yellow blob
        that is not yellow in the empty-track frame too (that is the room, free to update)."""
        r = max(3, round(self.colors.car_len / 4))
        if pose is not None:
            out = np.zeros((frame.shape[0] // 4, frame.shape[1] // 4), np.uint8)
            cv2.circle(out, (int(pose.x / 4), int(pose.y / 4)), r, 255, -1)
            return cv2.resize(out, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4), interpolation=cv2.INTER_AREA)
        m = mask(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), self.colors.marker)
        if hasattr(self, "acc"):
            room = cv2.resize(self.acc, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
            room = mask(cv2.cvtColor(cv2.convertScaleAbs(room), cv2.COLOR_BGR2HSV), self.colors.marker)
            m &= ~cv2.dilate(room, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        lo = self.colors.marker_min * r * r  # the sticker's smallest area, at quarter scale
        out = np.zeros_like(m)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= lo:
                x = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] // 2
                y = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] // 2
                cv2.circle(out, (int(x), int(y)), r + max(stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) // 2, 255, -1)
        return cv2.resize(out, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)

    def update(self, frame, pose=None):
        """Call with every frame and the car's pose if it was found."""
        self.n += 1
        if self.n % self.every:
            return
        diff = cv2.absdiff(frame, self.image).max(axis=2) > self.colors.diff
        free = self.protected(frame, pose) == 0
        self.changed = float(diff[free].mean()) if free.any() else 0.0
        same = cv2.erode((~diff).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & free
        cv2.accumulateWeighted(frame, self.acc, self.rate, mask=same.astype(np.uint8))
        stuck = diff & free
        self.count *= stuck
        self.count += stuck
        swap = self.count >= self.absorb
        if swap.any():
            self.acc[swap] = frame[swap]
            self.count[swap] = 0
        self.image = cv2.convertScaleAbs(self.acc)


@dataclass
class Pose:
    x: float        # pixels, centre of the car
    y: float
    heading: float  # radians, image coordinates (y points down)


def mask(hsv, rng):
    return cv2.inRange(hsv, np.array(rng[0], np.uint8), np.array(rng[1], np.uint8))


def foreground(frame, background, diff):
    """Pixels that differ from the empty-track frame: the car, wherever it is."""
    changed = (cv2.absdiff(frame, background).max(axis=2) > diff).astype(np.uint8) * 255
    return cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def scenery(background, colors):
    """Where the empty-track frame is itself yellow (a sticky note, a lit edge), widened
    a little for small shifts: yellow there is part of the room, never the sticker."""
    m = mask(cv2.cvtColor(background, cv2.COLOR_BGR2HSV), colors.marker)
    return cv2.dilate(m, np.ones((9, 9), np.uint8))


def marker_candidates(hsv, colors, fg=None, room=None):
    """Yellow blobs of about the sticker's size, largest first: (centroid, pixel coords).

    room: scenery() of the empty-track frame, whose yellow is ignored. Blobs cut by the
    frame's edge are skipped too: a sticker there is mostly out of view, and the room's
    edge is where most yellow clutter sits.
    """
    m = cv2.morphologyEx(mask(hsv, colors.marker), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # the black text leaves gaps
    if fg is not None:  # the floor can look yellow; the sticker is yellow and was not there before
        m &= cv2.dilate(fg, np.ones((5, 5), np.uint8))
    if room is not None:
        m &= ~room
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(m)
    lo, hi = colors.marker_min * colors.car_len**2, 0.25 * colors.car_len**2
    h, w = m.shape
    out = []
    for i in sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        x, y, bw, bh = (stats[i, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        if lo <= stats[i, cv2.CC_STAT_AREA] <= hi:
            ys, xs = np.nonzero(labels == i)
            out.append((centroids[i], np.column_stack([xs, ys]).astype(float)))
    return out


def _short_axis(points):
    """Unit vector along the sticker's short side, or None if it is not clearly oblong.

    The sticker's long side runs wheel to wheel, so its short side points along
    the car. The sign is not known from the sticker alone.
    """
    if len(points) < 20:
        return None
    vals, vecs = np.linalg.eigh(np.cov((points - points.mean(0)).T))
    return vecs[:, 0] if vals[1] > 2.0 * max(vals[0], 1e-6) else None


def _top_axis(frame, background, colors, sx, sy, points):
    """(found, direction): whether a car-sized top surrounds the sticker, and a unit
    vector along the car's length pointing to the sticker's end, or None when the
    top is not clearly longer than wide (seen end-on, or foreshortened).

    Taken from the car's top as the camera sees it: the patch around the sticker
    that differs strongly from the empty-track frame (the sticker and whatever
    covers the roof). Only strong change counts, so the dim side panels that show
    away from the image centre do not skew it. Unlike the sticker's own shape,
    this does not swing round when motion blur smears the sticker.
    """
    change = cv2.absdiff(frame, background).max(axis=2)
    on_sticker = change[points[:, 1].astype(int), points[:, 0].astype(int)]
    level = max(colors.diff, 0.4 * float(np.median(on_sticker)))
    r = int(1.2 * colors.car_len)
    x0, y0 = max(0, int(sx) - r), max(0, int(sy) - r)
    sub = (change[y0:int(sy) + r + 1, x0:int(sx) + r + 1] > level).astype(np.uint8)
    n, labels = cv2.connectedComponents(cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
    hits = labels[points[:, 1].astype(int) - y0, points[:, 0].astype(int) - x0]
    hits = hits[hits > 0]
    if not len(hits):
        return False, None
    ys, xs = np.nonzero(labels == np.bincount(hits).argmax())
    if not 0.1 * colors.car_len**2 <= len(xs) <= 0.8 * colors.car_len**2:
        return False, None  # a fragment, or joined to a hand, a foot or a shadow
    pts = np.column_stack([xs + x0, ys + y0]).astype(float)
    centre = pts.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((pts - centre).T))
    if vals[1] < 2.0 * vals[0]:
        return True, None  # not clearly longer than wide
    to_sticker = np.array([sx, sy]) - centre
    if abs(vecs[:, 1] @ to_sticker) < 0.1 * colors.car_len:
        return True, None  # sticker not at one end
    return True, (vecs[:, 1] if vecs[:, 1] @ to_sticker > 0 else -vecs[:, 1])


def find_car(hsv, colors, frame=None, background=None):
    """Car pose from the yellow hood sticker, or None.

    The sticker's long side runs wheel to wheel, so its short axis is the car's
    direction, and the car's body lies on one side of it. The body is whatever
    changed from the empty-track frame near the sticker; that works with the
    blue car on the blue tape. With no background frame the body is taken to be
    the dark pixels near the sticker (black hood, windows, spoiler), which needs
    a floor clearly lighter than those.
    """
    length = colors.car_len
    fg = foreground(frame, background, colors.diff) if background is not None and frame is not None else None
    room = scenery(background, colors) if fg is not None else None
    yy, xx = np.ogrid[:hsv.shape[0], :hsv.shape[1]]
    for (sx, sy), points in marker_candidates(hsv, colors, fg, room):
        near = (xx - sx) ** 2 + (yy - sy) ** 2 <= (0.9 * length) ** 2
        body = near & ((fg > 0) if fg is not None else (hsv[:, :, 2] < colors.dark_v))
        body[points[:, 1].astype(int), points[:, 0].astype(int)] = False
        ys, xs = np.nonzero(body)
        if len(xs) < 0.03 * length**2:
            continue  # yellow, but nothing car-like next to it
        back = np.array([sx - xs.mean(), sy - ys.mean()])  # body centroid -> sticker
        if np.hypot(*back) < 0.08 * length:
            continue
        # With an empty-track frame, the long axis of the car's top gives the direction. Otherwise,
        # or if the top is not clearly elongated, the sticker's short side does and the body only
        # says which end is the front; a sticker too small or blurred to show a clear shape falls
        # back to the body direction.
        top, direction = _top_axis(frame, background, colors, sx, sy, points) if fg is not None else (False, None)
        if fg is not None and colors.need_top and not top:
            continue  # yellow, but not on anything shaped like the car's top
        if direction is None:
            axis = _short_axis(points)
            direction = back / np.hypot(*back) if axis is None else (axis if axis @ back > 0 else -axis)
        if colors.cam_height_m:
            # The sticker is above the floor, so it appears pushed away from the point under
            # the camera. Pull it back to where the car actually stands on the floor.
            k = colors.marker_height_m / colors.cam_height_m
            sx, sy = sx - k * (sx - hsv.shape[1] / 2), sy - k * (sy - hsv.shape[0] / 2)
        cx = sx - colors.marker_ahead * length * direction[0]
        cy = sy - colors.marker_ahead * length * direction[1]
        return Pose(float(cx), float(cy), float(np.arctan2(direction[1], direction[0])))
    return None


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


def perceive(frame, colors=None, background=None):
    """Tape mask, car pose and car's-eye view for one camera frame."""
    colors = colors or Colors()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    tape = find_tape(hsv, colors)
    pose = find_car(hsv, colors, frame, background)
    if pose:
        # The car's body is blue like the tape. Blank it so it is not read as track.
        cv2.circle(tape, (int(pose.x), int(pose.y)), int(0.6 * colors.car_len), 0, -1)
    return Scene(pose, tape, car_view(tape, pose) if pose else None)
