"""A drawn track and a simple moving car, to run the real perception and controllers in a loop.

Not a model of the real car: speed, turning radius and delay are guesses until
calibrate.py has run. It checks that the pieces fit together and that the
steering sign is consistent from camera image to command.
"""
from collections import deque

import cv2
import numpy as np

from mustang.vision import perceive
from test_framework import TAPE, draw_car, floor

CENTRE, RADIUS = (640, 360), 250


def circle_track():
    img = floor()
    cv2.circle(img, CENTRE, RADIUS, TAPE, 12)
    return img


def drive(controller, laps_dir=1, ticks=500, speed=4.0, turn_radius=110.0, delay=3, start_offset=0.0, record=None):
    """Run the loop. laps_dir=1 goes clockwise on screen. Returns (radial errors, laps completed).

    speed is pixels per tick at the controller's throttle; delay is in ticks.
    """
    track = circle_track()
    a = 0.0
    x, y = CENTRE[0] + (RADIUS + start_offset) * np.cos(a), CENTRE[1] + (RADIUS + start_offset) * np.sin(a)
    heading = a + laps_dir * np.pi / 2
    queue = deque([(0, 0.0)] * delay)
    errors, swept, last = [], 0.0, a
    for _ in range(ticks):
        scene = perceive(draw_car(track.copy(), x, y, heading), background=track)
        steer, throttle = controller.act(scene)
        if scene.pose is None:
            steer, throttle = 0, 0.0
        if record is not None and scene.view is not None and throttle != 0:
            record.append((scene.view, (steer, int(np.sign(throttle)))))
        queue.append((steer, throttle))
        steer, throttle = queue.popleft()
        v = speed * throttle / 0.5
        heading += steer * v / turn_radius  # image y points down, so +steer (right) increases the angle
        x, y = x + v * np.cos(heading), y + v * np.sin(heading)
        errors.append(np.hypot(x - CENTRE[0], y - CENTRE[1]) - RADIUS)
        now = np.arctan2(y - CENTRE[1], x - CENTRE[0])
        swept += np.angle(np.exp(1j * (now - last)))
        last = now
    return np.array(errors), laps_dir * swept / (2 * np.pi)
