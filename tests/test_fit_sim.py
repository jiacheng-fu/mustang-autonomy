"""fit_sim.py recovers the car model from a log of the model driving."""
import numpy as np

import fit_sim


def test_fit_recovers_known_parameters(tmp_path):
    true = dict(delay=0.15, delay_steer=0.05, tau=0.6, fric=220.0, gain=16.0, stick=1.0, rev=0.8,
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
        # Cruising, a strong burst, a throttle too weak to move the car, nothing, and reverse.
        u[i:i + k] = rng.choice([0x28, 0x30, 0x0A, 0, -0x28], p=[0.3, 0.25, 0.15, 0.2, 0.1])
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
        push = true["gain"] * uu * (true["rev"] if uu < 0 else 1)
        if v != 0:
            new = v + (push - np.sign(v) * (true["fric"] + abs(v) / true["tau"])) * dt / sub
            v = 0.0 if new * v < 0 and abs(push) <= true["fric"] else new
        elif abs(push) > true["fric"]:
            v = (push - np.sign(push) * true["fric"]) * dt / sub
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
    cruise = true["tau"] * (true["gain"] * 0x28 - true["fric"])
    assert abs(fit_sim.steady(p, 0x28) - cruise) < 0.1 * cruise
    assert fit_sim.steady(p, 0x0A) == 0            # the weak throttle does not move it
    assert abs(p["fric"] - 220) < 70
    assert abs(p["delay"] - 0.15) < 0.08


def test_motor_power_is_found_per_log(tmp_path):
    """Two logs of the same car, one with a motor pushing 25% less: the fit tells them apart."""
    p = {k: v[0] for k, v in fit_sim.PARAMS.items()}
    rng = np.random.default_rng(2)
    paths = []
    for name, power in (("fresh", 1.0), ("tired", 0.75)):
        n, dt = 3000, 1 / 30
        t = np.arange(n) * dt
        u = np.repeat(rng.choice([0x28, 0x30, 0], n // 30 + 1, p=[0.4, 0.4, 0.2]), 30)[:n].astype(float)
        x, v, xs = 0.0, 0.0, []
        for k in range(n):
            xs.append(x)
            push = power * p["gain"] * u[max(k - 4, 0)]
            if v != 0:
                new = v + (push - p["fric"] - v / p["tau"]) * dt
                v = 0.0 if new < 0 and push <= p["fric"] * p["stick"] else new
            elif push > p["fric"] * p["stick"]:
                v = (push - p["fric"]) * dt
            x += v * dt
        path = tmp_path / f"{name}_drive.npz"
        np.savez(path, t=t, x=np.array(xs), y=np.full(n, 300.0), heading=np.zeros(n), steer=np.zeros(n),
                 throttle=u / fit_sim.SCALE)
        paths.append(path)
    data, names = fit_sim.load(paths)
    s = fit_sim.windows(data)
    power = fit_sim.fit_power(data, s, fit_sim.initial_state(data, s), dict(p, delay=4 / 30), len(names))
    assert abs(power[0] - 1.0) < 0.08 and abs(power[1] - 0.75) < 0.08
