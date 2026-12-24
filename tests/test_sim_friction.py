"""The simulator's car with friction: it reaches its top speed, coasts to a stop, and stays there."""
import numpy as np

from mustang.sim import DRIVE, STEER, STOP, CarParams, step

FORWARD = int(np.flatnonzero((DRIVE == 1) & (STEER == 0))[0])
BACK = int(np.flatnonzero((DRIVE == -1) & (STEER == 0))[0])


def test_car_with_friction():
    p = CarParams(v_max=0.26, tau_v=0.47, friction=0.38)
    s = np.zeros(4)
    for _ in range(200):
        s = step(s, FORWARD, p)
    assert abs(s[3] - p.v_max) < 0.005            # settles at the top speed
    coasted = 0
    while s[3] > 0:
        s = step(s, STOP, p)
        coasted += 1
    assert s[3] == 0 and 5 < coasted < 30          # stops in well under a second, and exactly
    assert step(s, STOP, p)[3] == 0                # and does not creep backwards
    for _ in range(200):
        s = step(s, BACK, p)
    assert abs(s[3] + p.v_max) < 0.005


def test_without_friction_nothing_changed():
    p = CarParams()
    s = step(np.zeros(4), FORWARD, p)
    assert np.isclose(s[3], p.v_max * p.dt / p.tau_v)
