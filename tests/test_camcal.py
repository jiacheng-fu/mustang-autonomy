"""Camera calibration from the car's outline, against a virtual camera with known answers."""
import numpy as np
import pytest

from mustang.camcal import fit, measure_car, plausible
from mustang.vision import Colors, perceive
from virtual_camera import Rig

SPOTS = [(-0.45, -0.22), (0, -0.2), (0.45, -0.22), (-0.5, 0), (0.05, 0.05), (0.5, 0), (-0.45, 0.22), (0, 0.2), (0.45, 0.22)]


@pytest.mark.parametrize("height, tilt", [(1.4, 0.0), (1.6, 6.0), (1.0, 3.0)])
def test_height_tilt_and_scale_recovered_from_the_car(height, tilt):
    rig, rng = Rig(height, tilt), np.random.default_rng(3)
    shots = [measure_car(rig.frame(x * height / 1.4, y * height / 1.4, rng.uniform(-3, 3)), rig.empty, Colors())
             for x, y in SPOTS]
    shots = [s for s in shots if s and plausible(s, width_m=0.116 * 24 / 55)]  # the drawing is wider than the real car
    assert len(shots) >= 5
    r = fit(shots, rig.empty.shape)
    assert abs(r["cam_height_m"] / height - 1) < 0.04
    assert abs(r["tilt_deg"] - tilt) < 2.0
    assert abs(r["px_per_m"] / (rig.f * np.cos(rig.tilt) / height) - 1) < 0.03


def test_one_shot_is_enough_for_scale_but_not_tilt():
    rig = Rig(1.4)
    r = fit([measure_car(rig.frame(0.05, 0.05, 0.4), rig.empty, Colors())], rig.empty.shape)
    assert r["tilt_deg"] is None and abs(r["cam_height_m"] / 1.4 - 1) < 0.04


def test_car_half_out_of_view_is_not_measured():
    rig = Rig(1.4)
    assert measure_car(rig.frame(0.62, 0.0, 0.0), rig.empty, Colors()) is None


def test_knowing_the_camera_height_removes_the_stickers_parallax():
    # Far from the centre of view the raised hood sticker appears pushed outward.
    rig = Rig(1.4)
    frame, true = rig.frame(0.5, 0.2, 0.0), rig.to_image(0.5, 0.2)
    plain = Colors(car_len=0.116 * rig.f / 1.4)
    aware = Colors(car_len=plain.car_len, cam_height_m=1.4)

    def off(colors):
        pose = perceive(frame, colors, rig.empty).pose
        return np.hypot(pose.x - true[0], pose.y - true[1])

    print(off(plain), off(aware))
    assert off(aware) < off(plain) and off(aware) < 5
