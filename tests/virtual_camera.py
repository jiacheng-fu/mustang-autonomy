"""A pinhole camera over a drawn floor, to test camera calibration with known answers.

The floor is drawn at 1 px per mm, then projected through a camera of known
height, tilt and field of view. The car is projected from its own height
above the floor, so it shows the same parallax a real one does.
"""
import cv2
import numpy as np

from mustang.camcal import CAR_LENGTH_M, focal_px
from test_framework import TAPE, WOOD, draw_car

SIZE = (720, 1280)          # image rows, cols
CANVAS = (3000, 4000)       # floor drawing, 1 px per mm, origin at its centre
CAR_DRAWN_PX = 55           # draw_car's length at scale 1 (-27..27 inclusive)


class Rig:
    def __init__(self, height_m, tilt_deg=0.0, fov_diag_deg=55.0, car_top_m=0.022):
        self.height, self.tilt, self.car_top = height_m, np.radians(tilt_deg), car_top_m
        self.f = focal_px(SIZE, fov_diag_deg)
        floor = np.clip(np.array(WOOD) + np.random.default_rng(0).integers(-6, 7, (*CANVAS, 3)), 0, 255).astype(np.uint8)
        cv2.circle(floor, (CANVAS[1] // 2, CANVAS[0] // 2), 450, TAPE, 24)  # 0.9 m circle of 24 mm tape
        self.floor = floor
        self.empty = cv2.warpPerspective(floor, self._h(0.0), SIZE[::-1], flags=cv2.INTER_AREA)

    def _h(self, plane_m):
        """Homography from floor-drawing pixels on a plane at this height to image pixels."""
        c, s = np.cos(self.tilt), np.sin(self.tilt)
        k = np.array([[self.f, 0, SIZE[1] / 2], [0, self.f, SIZE[0] / 2], [0, 0, 1]])
        r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        metres = np.array([[1e-3, 0, -CANVAS[1] / 2e3], [0, 1e-3, -CANVAS[0] / 2e3], [0, 0, 1]])
        return k @ r @ np.diag([1, 1, self.height - plane_m]) @ metres

    def to_image(self, x_m, y_m, plane_m=0.0):
        p = self._h(plane_m) @ np.array([x_m * 1e3 + CANVAS[1] / 2, y_m * 1e3 + CANVAS[0] / 2, 1.0])
        return p[:2] / p[2]

    def frame(self, x_m, y_m, heading):
        """Camera image with the car standing at this floor position (metres from the point under the lens)."""
        layer = np.zeros((*CANVAS, 3), np.uint8)
        draw_car(layer, x_m * 1e3 + CANVAS[1] / 2, y_m * 1e3 + CANVAS[0] / 2, heading,
                 scale=CAR_LENGTH_M * 1e3 / CAR_DRAWN_PX)
        car = cv2.warpPerspective(layer, self._h(self.car_top), SIZE[::-1], flags=cv2.INTER_AREA)
        out = self.empty.copy()
        seen = car.any(axis=2)
        out[seen] = car[seen]
        return out
