"""Calibration maths and the move runner, on synthetic data with a fake car and camera."""
import asyncio
import types

import numpy as np

import calibrate
from mustang.calib import delay, speed, summarize, turn_radius

DT = 0.04


def straight_run(v=200.0, rest=15, lag=4, n=60):
    """Car at rest, commanded at tick `rest`, starts moving `lag` ticks later at v px/s."""
    t = np.arange(n) * DT
    x = 300 + v * np.clip(t - (rest + lag) * DT, 0, None)
    throttle = (np.arange(n) >= rest) * 0.5
    return dict(t=t, x=x, y=np.full(n, 360.0), heading=np.zeros(n), steer=np.zeros(n), throttle=throttle)


def test_speed_and_delay_recovered_from_a_straight_run():
    run = straight_run()
    assert abs(speed(run["t"], run["x"], run["y"], run["throttle"]) - 200) < 1
    assert abs(delay(run["t"], run["x"], run["y"], run["throttle"]) - 4 * DT) < 1.5 * DT
    assert abs(summarize(run, px_per_m=1000)["speed"] - 0.2) < 0.001


def test_turn_radius_from_a_partial_arc_with_dropouts():
    a = np.linspace(0, np.pi, 80)
    x, y = 640 + 150 * np.cos(a), 360 + 150 * np.sin(a)
    x[10:14] = np.nan
    assert abs(turn_radius(x, y, np.ones(80)) - 150) < 0.5
    assert turn_radius(x[:5], y[:5], np.ones(5)) is None


def test_move_stops_near_the_frame_edge_and_leaves_the_car_stopped():
    state = {"x": 1000.0, "stamp": 0.0}

    class FakeCamera:
        def read(self):
            state["stamp"] += 1
            return np.zeros((720, 1280, 3), np.uint8), state["stamp"]

    class FakeCar:
        steer, throttle = 0, 0.0

        def set(self, steer, throttle):
            self.steer, self.throttle = steer, throttle
            state["x"] += 40 * throttle  # runs off to the right

        def stop(self):
            self.set(0, 0.0)

    def perceive(frame):
        return types.SimpleNamespace(pose=types.SimpleNamespace(x=state["x"], y=360.0, heading=0.0))

    car = FakeCar()
    run, reason = asyncio.run(calibrate.run_move(
        "t", 2.0, lambda k: (0, 0.5), car, FakeCamera(), perceive, lambda *k: False, 90, 5))
    assert reason == "near the edge of the frame" and car.throttle == 0.0
    assert run["t"][-1] < 1.5 and run["x"][-1] >= 1280 - 90
