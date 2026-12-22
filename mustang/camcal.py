"""Camera scale, height and tilt from the car's own outline.

The car is a known size, so its apparent size in the image gives the scale at
that spot. Placed at several spots around the frame, the way that scale
changes across the image gives the camera's tilt, and with the lens's field
of view the scale gives the camera's distance from the floor.

Car dimensions are nominal: the real 2024 Mustang Dark Horse is 4818 mm long
and about 1920 mm wide, which at 1:41 is 117.5 x 46.8 mm; retailers list the
model at 4.5 in (114 mm). Measure the car with a ruler and pass the real
length for a better scale. The field of view defaults to the Logitech C270's
55 degrees diagonal; a different webcam changes the height estimate, not the
scale.
"""
import cv2
import numpy as np

from .vision import foreground, mask

CAR_LENGTH_M = 0.116
CAR_WIDTH_M = 0.047
OUTLINE_HEIGHT_M = 0.015  # the body's widest outline sits about this far above the floor
FOV_DIAG_DEG = 55.0


def focal_px(shape, fov_diag_deg=FOV_DIAG_DEG):
    h, w = shape[:2]
    return 0.5 * np.hypot(w, h) / np.tan(np.radians(fov_diag_deg) / 2)


def shadow(frame, background):
    """Pixels that are just a darker copy of the empty floor: a shadow, not the car."""
    ratio = frame.astype(np.float32) / np.maximum(background.astype(np.float32), 1)
    lo, hi = ratio.min(axis=2), ratio.max(axis=2)
    return (hi < 0.97) & (lo > 0.45) & (hi - lo < 0.08)


def measure_car(frame, background, colors):
    """Outline of the car in one frame, or None: centre, length, width (pixels) and the
    direction of its long axis (radians).

    Needs the empty-track frame. The car should be off the tape (its blue body
    vanishes against blue tape) and not in hard shadow.
    """
    fg = foreground(frame, background, colors.diff)
    fg[shadow(frame, background)] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    yellow = mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), colors.marker) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    best, best_yellow = None, 4
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 80:
            continue
        overlap = int((yellow & (labels == i)).sum())
        if overlap > best_yellow:
            best, best_yellow = i, overlap
    if best is None:
        return None
    # Soft edges make a plain threshold too generous. Keep pixels that differ from the
    # floor by at least half as much as the car's interior does, i.e. the half-way edge.
    blob = labels == best
    change = cv2.absdiff(frame, background).max(axis=2)
    edge = blob & (change >= 0.5 * np.median(change[blob]))
    ys, xs = np.nonzero(edge)
    if xs.min() < 3 or ys.min() < 3 or xs.max() > frame.shape[1] - 4 or ys.max() > frame.shape[0] - 4:
        return None  # partly out of view
    rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
    box = cv2.boxPoints(rect)
    side_a, side_b = box[1] - box[0], box[2] - box[1]
    long_side, short_side = (side_a, side_b) if np.hypot(*side_a) >= np.hypot(*side_b) else (side_b, side_a)
    return {"x": float(rect[0][0]), "y": float(rect[0][1]),
            "length_px": float(np.hypot(*long_side)), "width_px": float(np.hypot(*short_side)),
            "angle": float(np.arctan2(long_side[1], long_side[0]))}


def plausible(shot, length_m=CAR_LENGTH_M, width_m=CAR_WIDTH_M, tol=0.2):
    """Whether the outline has the car's proportions (a shadow or the tape distorts them)."""
    return abs(shot["length_px"] / shot["width_px"] / (length_m / width_m) - 1) < tol


def _lengths(params, ends_a, ends_b):
    """Real-world distance between each car's two ends for a floor plane (tx, ty, dist)."""
    tx, ty, dist = params
    n = np.array([tx, ty, 1.0]) / np.sqrt(tx * tx + ty * ty + 1)
    a = ends_a * (dist / (ends_a @ n))[:, None]
    b = ends_b * (dist / (ends_b @ n))[:, None]
    return np.linalg.norm(a - b, axis=1)


def fit(shots, shape, length_m=CAR_LENGTH_M, fov_diag_deg=FOV_DIAG_DEG):
    """Scale, height and tilt from outlines measured at different spots.

    Each outline's two ends are projected onto a tilted floor plane; the plane
    is adjusted until every car comes out the right length. One shot gives the
    scale. Tilt needs four or more spread over the frame; with fewer, the
    camera is assumed to look straight down.
    """
    h, w = shape[:2]
    f = focal_px(shape, fov_diag_deg)
    centre = np.array([[s["x"] - w / 2, s["y"] - h / 2] for s in shots])
    half = np.array([[np.cos(s["angle"]), np.sin(s["angle"])] for s in shots]) \
        * np.array([s["length_px"] for s in shots])[:, None] / 2
    ends_a = np.column_stack([centre + half, np.full(len(shots), f)])
    ends_b = np.column_stack([centre - half, np.full(len(shots), f)])
    spread = np.hypot(*centre.std(axis=0)) if len(shots) > 1 else 0.0
    with_tilt = len(shots) >= 4 and spread > 0.12 * np.hypot(w, h)

    params = np.array([0.0, 0.0, f * length_m / np.median([s["length_px"] for s in shots])])
    free = [0, 1, 2] if with_tilt else [2]
    for _ in range(30):  # Gauss-Newton with a numerical Jacobian
        resid = _lengths(params, ends_a, ends_b) - length_m
        jac = np.empty((len(shots), len(free)))
        for j, k in enumerate(free):
            step = np.zeros(3)
            step[k] = 1e-5
            jac[:, j] = (_lengths(params + step, ends_a, ends_b) - length_m - resid) / 1e-5
        delta, *_ = np.linalg.lstsq(jac, -resid, rcond=None)
        params[free] += delta
        if np.abs(delta).max() < 1e-9:
            break
    tx, ty, dist = params
    resid = _lengths(params, ends_a, ends_b) - length_m
    normal = np.array([tx, ty, 1.0]) / np.sqrt(tx * tx + ty * ty + 1)
    height = dist + OUTLINE_HEIGHT_M  # the outline sits a little above the floor

    def floor_scale(u, v):  # px per metre on the floor at an image point (across the tilt direction)
        return float(np.array([u, v, f]) @ normal / height)

    out = {"shots": len(shots), "focal_px": float(f), "fov_diag_deg": fov_diag_deg, "car_length_m": length_m,
           "px_per_m": floor_scale(0, 0),
           "car_len_px": float(np.median([s["length_px"] for s in shots])),
           "cam_height_m": float(height),
           "scatter": float(np.sqrt(np.mean((resid / length_m) ** 2))) if len(shots) > 1 else None,
           "tilt_deg": None}
    if with_tilt:
        corners = [floor_scale(u, v) for u in (-w / 2, w / 2) for v in (-h / 2, h / 2)]
        out["tilt_deg"] = float(np.degrees(np.arctan(np.hypot(tx, ty))))
        # Direction in the image (degrees, 0 = right, 90 = down) where the floor is nearest the camera.
        out["near_side_deg"] = float(np.degrees(np.arctan2(ty, tx)))
        out["scale_variation"] = float((max(corners) - min(corners)) / out["px_per_m"])
    return out
