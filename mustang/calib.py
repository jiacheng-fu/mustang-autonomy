"""Measurements from a logged calibration run. Pure numpy, no hardware.

A run is a set of per-tick arrays: t (seconds), x, y, heading (NaN where the
car was not detected), steer and throttle (the command sent on that tick).
Distances are in camera pixels unless px_per_m is given.
"""
import numpy as np


def _moving(throttle):
    """Index of the first tick with a non-zero throttle command, or None."""
    on = np.nonzero(np.asarray(throttle) != 0)[0]
    return int(on[0]) if len(on) else None


def speed(t, x, y, throttle):
    """Median speed over the second half of the driven part of the run."""
    start = _moving(throttle)
    if start is None:
        return None
    ok = np.isfinite(x) & (np.arange(len(t)) >= start) & (np.asarray(throttle) != 0)
    idx = np.nonzero(ok)[0]
    idx = idx[len(idx) // 2:]
    if len(idx) < 3:
        return None
    step = np.hypot(np.diff(x[idx]), np.diff(y[idx])) / np.diff(t[idx])
    return float(np.median(step))


def delay(t, x, y, throttle, min_move=4.0):
    """Seconds from the first throttle command to the car visibly moving.

    'Moving' means further from its resting position than min_move pixels or
    six times the resting jitter, whichever is larger. Includes camera latency.
    """
    start = _moving(throttle)
    if start is None or start < 3:
        return None
    rest = np.isfinite(x[:start])
    if rest.sum() < 3:
        return None
    x0, y0 = np.median(x[:start][rest]), np.median(y[:start][rest])
    jitter = np.hypot(x[:start][rest] - x0, y[:start][rest] - y0).std()
    moved = np.hypot(x - x0, y - y0) > max(min_move, 6 * jitter)
    after = np.nonzero(moved & (np.arange(len(t)) >= start))[0]
    return float(t[after[0]] - t[start]) if len(after) else None


def turn_radius(x, y, steer):
    """Radius of the circle fitted to the positions logged while steering.

    Algebraic least-squares fit. Returns None with fewer than 8 points, and
    needs a decent arc (a quarter turn or more) to be trustworthy.
    """
    ok = np.isfinite(x) & (np.asarray(steer) != 0)
    if ok.sum() < 8:
        return None
    px, py = x[ok], y[ok]
    a = np.column_stack([px, py, np.ones(len(px))])
    (cx2, cy2, c), *_ = np.linalg.lstsq(a, px**2 + py**2, rcond=None)
    cx, cy = cx2 / 2, cy2 / 2
    return float(np.sqrt(c + cx**2 + cy**2))


def summarize(run, px_per_m=None):
    """Dict of the measurements that make sense for this run."""
    t, x, y = run["t"], run["x"], run["y"]
    steer, throttle = run["steer"], run["throttle"]
    scale = 1.0 / px_per_m if px_per_m else 1.0
    unit = "m" if px_per_m else "px"
    out = {"unit": unit, "detected": float(np.isfinite(x).mean())}
    v = speed(t, x, y, throttle)
    if v is not None:
        out["speed"] = v * scale
    d = delay(t, x, y, throttle)
    if d is not None:
        out["delay_s"] = d
    if np.any(np.asarray(steer) != 0):
        r = turn_radius(x, y, steer)
        if r is not None:
            out["radius"] = r * scale
    return out
