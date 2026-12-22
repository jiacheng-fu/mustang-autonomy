"""Fit the car model to real driving: speed, how fast it picks up and slows down, delay, turns.

    python fit_sim.py                          # every driving log under data/calib/
    python fit_sim.py data/calib/x.npz ...     # particular logs

A log is an .npz with t, x, y, heading, steer, throttle per camera frame:
positions in camera pixels, throttle as the offset sent divided by 0x50 (what
autocal.py writes to <session>/drive/log.npz, and the keyboard logs). Each log
is cut into 1 s stretches; the model runs through each one from the logged
position, heading and speed with the logged commands, and its parameters are
tuned until it ends where the car did.

Prints the fitted values and how far off the model ends up, against the
simulator's current guesses. Writes data/calib/sim_fit.json, which
CarParams.fitted() reads, in metres at vision.json's px_per_m.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CALIB = Path(__file__).parent / "data" / "calib"
OUT = CALIB / "sim_fit.json"
SCALE = 0x50          # throttle 1.0 in the logs is this offset from neutral
WINDOW, DT = 1.0, 1 / 60

# name: (start, low, high). Speeds in px/s, radii in px, times in s.
PARAMS = {
    "delay": (0.20, 0.0, 0.5),       # command to the wheels pushing
    "delay_steer": (0.10, 0.0, 0.5),
    "tau": (0.6, 0.05, 2.5),         # first-order pick-up of speed under throttle
    "coast": (300.0, 30.0, 1200.0),  # deceleration with the throttle off, px/s^2
    "v28": (270.0, 50.0, 600.0),     # steady speed at offset 0x28
    "slope": (15.0, 0.0, 40.0),      # extra px/s per unit of offset above 0x28
    "rev": (0.8, 0.2, 1.5),          # reverse speed as a fraction of forward
    "r_left": (125.0, 60.0, 250.0),
    "r_right": (125.0, 60.0, 250.0),
}


def default_logs():
    found = sorted(CALIB.glob("*drive*.npz")) + sorted(CALIB.glob("*/drive/log.npz"))
    return [p for p in found if p.name != OUT.name]


def load(paths):
    """Concatenated logs, each shifted 1e5 s past the last so no stretch spans two."""
    parts, offset = [], 0.0
    for p in paths:
        d = np.load(p, allow_pickle=True)
        if not {"t", "x", "y", "heading", "steer", "throttle"} <= set(d.files):
            print(f"skipping {p}: not a driving log")
            continue
        t, x, y = d["t"].astype(float), d["x"].astype(float), d["y"].astype(float)
        ok = np.isfinite(x) & np.isfinite(y)
        # Drop detections that jump faster than the car can go: misreads.
        keep = ok.copy()
        idx = np.flatnonzero(ok)
        for a, b in zip(idx[:-1], idx[1:]):
            if np.hypot(x[b] - x[a], y[b] - y[a]) > 1500 * max(t[b] - t[a], 1 / 30):
                keep[b] = False
        parts.append(dict(t=t + offset, x=np.where(keep, x, np.nan), y=np.where(keep, y, np.nan),
                          h=d["heading"].astype(float), steer=d["steer"].astype(float),
                          u=np.rint(d["throttle"].astype(float) * SCALE), name=p.name))
        offset = parts[-1]["t"][-1] + 1e5
    if not parts:
        raise SystemExit("no driving logs")
    return {k: np.concatenate([p[k] for p in parts]) for k in ("t", "x", "y", "h", "steer", "u")}, \
        [p["name"] for p in parts]


def windows(L, every=3):
    """Start rows of 1 s stretches seen throughout, with something happening in them."""
    t, x = L["t"], L["x"]
    seen = np.isfinite(x)
    starts = []
    for i in range(5, len(t) - 5, every):
        if not (seen[i - 3] and seen[i] and seen[i + 3]):
            continue
        j = np.searchsorted(t, t[i] + WINDOW)
        if j >= len(t) or t[j] - t[i] > WINDOW + 0.1 or not seen[j]:
            continue
        seg = slice(i, j + 1)
        gaps = np.diff(t[seg][seen[seg]])
        if len(gaps) == 0 or gaps.max() > 0.2:
            continue
        lo = np.searchsorted(t, t[i] - 0.5)
        if not L["u"][lo:j].any():
            continue  # standing still with nothing sent: nothing to learn
        starts.append(i)
    return np.array(starts)


def initial_state(L, s):
    """Position, heading and signed speed along the heading at each start row."""
    t, x, y, h = L["t"], L["x"], L["y"], L["h"]
    dt = t[s + 3] - t[s - 3]
    vx, vy = (x[s + 3] - x[s - 3]) / dt, (y[s + 3] - y[s - 3]) / dt
    speed = np.hypot(vx, vy)
    v = vx * np.cos(h[s]) + vy * np.sin(h[s])
    travel = np.arctan2(vy, vx)
    # Moving: the direction of travel is a better heading than the detector's, which can be
    # off by 10 degrees. Backwards travel points the other way.
    head = np.where(speed > 60, np.where(v >= 0, travel, travel + np.pi), h[s])
    return x[s], y[s], head, np.where(speed > 20, np.sign(v) * speed, 0.0)


def command(L, times):
    idx = np.clip(np.searchsorted(L["t"], times, side="right") - 1, 0, len(L["t"]) - 1)
    return L["steer"][idx], L["u"][idx]


def simulate(L, s, p, state0):
    x, y, h, v = (a.copy() for a in state0)
    t0 = L["t"][s]
    n = int(round(WINDOW / DT))
    mids = {}
    for k in range(n):
        now = t0 + k * DT
        _, u = command(L, now - p["delay"])
        steer, _ = command(L, now - p["delay_steer"])
        d = np.sign(u)
        target = d * np.maximum(0.0, p["v28"] + p["slope"] * (np.abs(u) - 0x28)) * np.where(d < 0, p["rev"], 1.0)
        on = u != 0
        coasting = np.sign(v) * np.maximum(0.0, np.abs(v) - p["coast"] * DT)
        v = np.where(on, v + (target - v) * min(1.0, DT / p["tau"]), coasting)
        r = np.where(steer < 0, p["r_left"], p["r_right"])
        h = h + v / r * steer * DT
        x = x + v * np.cos(h) * DT
        y = y + v * np.sin(h) * DT
        if k == n // 2 - 1:
            mids = (x.copy(), y.copy())
    return mids, (x, y)


def errors(L, s, p, state0):
    """Distance in px between where the model and the car were, half way and at the end."""
    (mx, my), (ex, ey) = simulate(L, s, p, state0)
    out = []
    for frac, (px, py) in ((0.5, (mx, my)), (1.0, (ex, ey))):
        tt = L["t"][s] + frac * WINDOW
        j = np.searchsorted(L["t"], tt)
        ok = np.isfinite(L["x"][j])
        e = np.hypot(px - L["x"][j], py - L["y"][j])
        out.append(np.where(ok, e, np.nan))
    return np.array(out)


def loss(L, s, p, state0):
    e = errors(L, s, p, state0)
    e = e[np.isfinite(e)]
    return float(np.mean(np.where(e < 30, e**2 / 60, e - 15)))  # Huber: misreads count less


def fit(L, s, state0, sweeps=4, steps=13):
    p = {k: v[0] for k, v in PARAMS.items()}
    span = {k: (hi - lo) / 2 for k, (_, lo, hi) in PARAMS.items()}
    best = loss(L, s, p, state0)
    for _ in range(sweeps):
        for k, (_, lo, hi) in PARAMS.items():
            for value in np.linspace(max(lo, p[k] - span[k]), min(hi, p[k] + span[k]), steps):
                trial = dict(p, **{k: float(value)})
                f = loss(L, s, trial, state0)
                if f < best:
                    best, p = f, trial
            span[k] /= 2.5
    return p, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="*")
    args = ap.parse_args()
    paths = [Path(p) for p in args.logs] or default_logs()
    L, names = load(paths)
    s = windows(L)
    if len(s) < 50:
        raise SystemExit(f"only {len(s)} usable stretches of driving: record more")
    rng = np.random.default_rng(0)
    rng.shuffle(s)
    half = len(s) // 2
    train, test = np.sort(s[:half]), np.sort(s[half:])  # tuned on one half, judged on the other
    st_train, st_test = initial_state(L, train), initial_state(L, test)
    print(f"{len(s)} one-second stretches from {', '.join(names)}")

    from mustang.vision import Colors
    px_per_m = Colors.load().px_per_m or 650.0
    p, _ = fit(L, train, st_train)

    # The simulator's guesses, in pixels, for comparison: CarParams in metres.
    from mustang.sim import CarParams
    g = CarParams()
    guess = dict(p, delay=g.delay_ticks * g.dt, delay_steer=g.delay_ticks * g.dt, tau=g.tau_v,
                 coast=g.v_max * px_per_m / g.tau_v, v28=g.v_max * px_per_m, slope=0.0, rev=1.0,
                 r_left=g.turn_radius * px_per_m, r_right=g.turn_radius * px_per_m)
    for label, q in (("fitted", p), ("current guesses", guess)):
        e = errors(L, test, q, st_test)
        print(f"{label:16s} after 0.5 s: median {np.nanmedian(e[0]):5.1f} px, 90% within {np.nanpercentile(e[0], 90):5.1f}; "
              f"after 1 s: median {np.nanmedian(e[1]):5.1f} px, 90% within {np.nanpercentile(e[1], 90):5.1f}")

    cruise = p["v28"] + p["slope"] * (0x2A - 0x28)
    rows = [("delay, throttle", f"{p['delay']:.2f} s"), ("delay, steering", f"{p['delay_steer']:.2f} s"),
            ("speed pick-up time constant", f"{p['tau']:.2f} s"),
            ("coasting deceleration", f"{p['coast']:.0f} px/s^2 ({p['coast'] / px_per_m:.2f} m/s^2)"),
            ("steady speed at 0x28", f"{p['v28']:.0f} px/s ({p['v28'] / px_per_m:.2f} m/s)"),
            ("steady speed at 0x2A", f"{cruise:.0f} px/s ({cruise / px_per_m:.2f} m/s)"),
            ("per unit of throttle above 0x28", f"{p['slope']:.1f} px/s"),
            ("reverse speed vs forward", f"{p['rev']:.2f}"),
            ("full-lock radius, left", f"{p['r_left']:.0f} px ({p['r_left'] / px_per_m:.3f} m)"),
            ("full-lock radius, right", f"{p['r_right']:.0f} px ({p['r_right'] / px_per_m:.3f} m)")]
    for k, v in rows:
        print(f"  {k:34s} {v}")
    car = {"v_max": round(cruise / px_per_m, 3), "tau_v": round(p["tau"], 3),
           "turn_radius": round((p["r_left"] + p["r_right"]) / 2 / px_per_m, 3),
           "delay_ticks": int(round(p["delay"] / CarParams().dt)), "coast": round(p["coast"] / px_per_m, 3)}
    OUT.write_text(json.dumps({"px": {k: round(v, 3) for k, v in p.items()}, "px_per_m": px_per_m,
                               "car_params": car, "logs": names, "stretches": int(len(s))}, indent=1))
    print(f"CarParams.fitted(): {car}\n-> {OUT}")
    print("Metres use px_per_m from vision.json; the camera's tilt makes that scale vary across the "
          "view, so they are approximate until the camera is calibrated.")


if __name__ == "__main__":
    main()
