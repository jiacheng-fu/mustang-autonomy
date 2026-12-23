import math

import numpy as np

from mustang.arena import Arena

BOX = [(100, 100), (1180, 100), (1180, 620), (100, 620)]


def test_room_is_signed_distance():
    a = Arena(BOX)
    assert abs(float(a.room(640, 360)) - 260) < 3   # 260 px to the top and bottom edges
    assert abs(float(a.room(150, 360)) - 50) < 3
    assert float(a.room(50, 360)) < -45
    assert float(a.room(-100, 360)) < -190            # off the frame counts too
    assert a.room(np.array([640, 50]), np.array([360, 360])).shape == (2,)


def test_default_arena_without_a_file(tmp_path):
    a = Arena.load(tmp_path / "missing.json")
    assert float(a.room(640, 360)) > 200 and float(a.room(20, 20)) < 0


def test_full_right_turns_clockwise_on_screen():
    a = Arena(BOX, radius=120)
    x, y, h = a.arc(640, 360, 0.0, +1, +1, 120 * math.pi / 2)
    assert abs(h[-1] - math.pi / 2) < 1e-9             # heading east, a quarter turn right: south
    assert abs(x[-1] - 760) < 1e-6 and abs(y[-1] - 480) < 1e-6  # y points down
    centre = (640, 480)
    assert np.allclose(np.hypot(x - centre[0], y - centre[1]), 120)


def test_reversing_retraces_the_same_circle():
    a = Arena(BOX, radius=120)
    x, y, h = a.arc(640, 360, 0.0, -1, -1, 100)
    assert np.allclose(np.hypot(x - 640, y - 240), 120)  # full left's centre is to the left (north)
    assert x[-1] < 640                                   # going backwards


def test_feasible_looks_at_the_leading_bumper():
    a = Arena(BOX, look=40)
    # 80 px from the right edge, facing it: 30 px forward puts the bumper 10 px out.
    assert not a.feasible(1100, 360, 0.0, 0, +1, 50)
    assert a.feasible(1100, 360, 0.0, 0, +1, 30)
    assert a.feasible(1100, 360, 0.0, 0, -1, 300)        # backing away is fine
    # Already outside: only moves that make it no worse.
    assert a.feasible(1200, 360, math.pi, 0, +1, 100)
    assert not a.feasible(1200, 360, 0.0, 0, +1, 10)


def test_straight_clear():
    a = Arena(BOX, look=40)
    f = a.straight_clear(np.array([[640.0]]), np.array([[360.0]]), np.array([[0.0]]), +1)
    assert abs(float(f[0]) - (1180 - 640 - 40)) <= 10


def test_unattended_calibration_stays_inside_in_simulation(tmp_path):
    import autocal

    arena = Arena(BOX)
    r = autocal.simulate(["circles", "step"], start=(400, 500, -30), arena=arena, out=tmp_path, echo=False)
    assert r["moves"] >= 2
    assert r["min_room"] > -20                          # the car's centre, never more than a little past the line
    assert abs(r["radii"][-1] - 126) < 10 and abs(r["radii"][1] - 123) < 10  # measured from the circles
    assert (tmp_path / "circle_left_1.npz").exists() and (tmp_path / "drive" / "log.npz").exists()


def test_a_car_already_outside_cannot_creep_along_the_edge():
    a = Arena(BOX, look=40)
    # Bumper 10 px past the right edge, facing up along it: no further out, but no way back in either.
    assert not a.feasible(1190, 360, -math.pi / 2, 0, +1, 100)
    # Angled out a little and turning back in: the bumper first goes further out, and every
    # check would allow a little more of that. Refused; turning back in from facing up is fine.
    assert not a.feasible(1190, 360, math.radians(-70), -1, +1, 40)
    assert a.feasible(1190, 360, -math.pi / 2, -1, +1, 100)
