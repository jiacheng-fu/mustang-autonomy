"""fit_sim.py recovers the car model from a log of the model driving."""
import numpy as np

import fit_sim


def test_fit_recovers_known_parameters(tmp_path):
    true = dict(delay=0.15, delay_steer=0.05, tau=0.9, coast=320.0, v28=280.0, slope=15.0, rev=0.8,
                r_left=130.0, r_right=118.0)
    rng = np.random.default_rng(1)
    n, dt = 9000, 1 / 30  # five minutes of camera frames
    t = np.arange(n) * dt
    # Commands held for 0.5-2 s: forward at 0x28 or 0x2A, reverse, or nothing; any steering.
    steer, u = np.zeros(n), np.zeros(n)
    i = 0
    while i < n:
        k = int(rng.uniform(15, 60))
        steer[i:i + k] = rng.integers(-1, 2)
        u[i:i + k] = rng.choice([0x28, 0x2A, 0, -0x28], p=[0.35, 0.35, 0.2, 0.1])
        i += k
    L = {"t": t, "steer": steer, "u": u}
    x, y, h, v = 640.0, 360.0, 0.0, 0.0
    xs, ys, hs = [], [], []
    sub = 4
    for k in range(n * sub):  # the same model, finer steps
        now = k * dt / sub
        if k % sub == 0:
            xs.append(x), ys.append(y), hs.append(h)
        _, uu = fit_sim.command(L, np.array([now - true["delay"]]))
        ss, _ = fit_sim.command(L, np.array([now - true["delay_steer"]]))
        uu, ss = uu[0], ss[0]
        if uu:
            target = np.sign(uu) * (true["v28"] + true["slope"] * (abs(uu) - 0x28)) * (true["rev"] if uu < 0 else 1)
            v += (target - v) * (dt / sub) / true["tau"]
        else:
            v = np.sign(v) * max(0.0, abs(v) - true["coast"] * dt / sub)
        if ss:
            h += v / (true["r_left"] if ss < 0 else true["r_right"]) * ss * dt / sub
        x += v * np.cos(h) * dt / sub
        y += v * np.sin(h) * dt / sub
    log = tmp_path / "synthetic_drive.npz"
    np.savez(log, t=t, x=np.array(xs) + rng.normal(0, 1, n), y=np.array(ys) + rng.normal(0, 1, n),
             heading=np.array(hs) + rng.normal(0, 0.05, n), steer=steer, throttle=u / fit_sim.SCALE)

    data, _ = fit_sim.load([log])
    s = fit_sim.windows(data)
    p, _ = fit_sim.fit(data, s, fit_sim.initial_state(data, s))
    assert abs(p["r_left"] - 130) < 13 and abs(p["r_right"] - 118) < 12
    assert abs(p["v28"] - 280) < 28
    assert abs(p["coast"] - 320) < 80
    assert abs(p["delay"] - 0.15) < 0.08
