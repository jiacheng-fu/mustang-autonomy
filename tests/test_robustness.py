"""Start help for a weak car, and an empty-track frame that keeps up with the light."""
import cv2
import numpy as np

from mustang import controllers
from mustang.car import KICK, KICK_REV, KICK_STEP, Car
from mustang.controllers import Teleop
from mustang.vision import Background, Colors, Pose, load_background


def test_start_from_rest_kicks_with_wheels_straight():
    car = Car()
    assert car._assisted(1, 0x2A, 10.0) == (0, 0x2A + KICK)      # kick, wheels straight
    assert car._assisted(1, 0x2A, 10.3) == (0, 0x2A)             # kick over, still not known to move
    assert car._assisted(1, 0x2A, 10.6) == (1, 0x2A)             # now it turns
    assert car._assisted(0, 0, 10.7) == (0, 0)
    assert car._assisted(-1, -0x2A, 11.0) == (0, -0x2A - KICK_REV)  # reverse kicks harder


def test_moving_car_turns_at_once_and_a_stuck_one_is_kicked_harder():
    car = Car()
    car._assisted(1, 0x2A, 0.0)
    car.moving = True
    assert car._assisted(1, 0x2A, 0.3) == (1, 0x2A)
    car = Car()
    car.moving = False
    car._assisted(0, 0x2A, 0.0)
    assert car._assisted(0, 0x2A, 0.8) == (0, 0x2A + KICK + KICK_STEP)
    car._assisted(0, 0x2A, 1.6)
    assert car._assisted(0, 0x2A, 2.4) == (0, 0x2A)  # at most two retries


def test_assist_off_sends_the_command_as_is():
    car = Car(assist=False)
    car.set(1, 0.525)
    assert car._packet()[1] == 0xFF and car._packet()[3] == 0x80 + 0x2A


def test_teleop_ignores_letters_unless_asked(monkeypatch):
    held = {"w", "d"}
    monkeypatch.setattr(controllers, "down", lambda *keys: any(k in held for k in keys))
    assert Teleop(0.5).act(None) == (0, 0.0)
    assert Teleop(0.5, letters=True).act(None) == (1, 0.5)
    held = {"up", "left"}
    assert Teleop(0.5).act(None) == (-1, 0.5)


def scene(floor, car_at=None):
    """A dark floor, and optionally the car: a light top with a yellow sticker at its front."""
    f = np.full((720, 1280, 3), floor, np.uint8)
    if car_at:
        x, y = car_at
        cv2.rectangle(f, (x - 30, y - 14), (x + 30, y + 14), (90, 90, 90), -1)
        cv2.rectangle(f, (x + 18, y - 14), (x + 26, y + 14), (0, 200, 220), -1)
    return f


def test_background_follows_the_light_but_not_the_car():
    colors = Colors(car_len=75.0, diff=18, marker=((20, 120, 140), (35, 255, 255)))
    bg = Background(scene(20), colors, every=1, absorb_s=1.0, fps=10)
    brighter = scene(45, car_at=(640, 360))
    pose = Pose(630, 360, 0.0)
    for _ in range(30):
        bg.update(brighter, pose)
    away = cv2.absdiff(bg.image, scene(45)).max(axis=2)
    assert away[100:200, 100:400].max() <= 2       # the floor caught up with the light
    car = cv2.absdiff(bg.image, brighter).max(axis=2)
    assert car[350:370, 615:665].min() > colors.diff  # the car did not fade into it


def test_lost_car_does_not_fade_near_its_sticker():
    colors = Colors(car_len=75.0, diff=18, marker=((20, 120, 140), (35, 255, 255)))
    bg = Background(scene(20), colors, every=1, absorb_s=1.0, fps=10)
    parked = scene(20, car_at=(640, 360))
    for _ in range(30):
        bg.update(parked, None)
    assert cv2.absdiff(bg.image, parked).max(axis=2)[350:370, 615:665].min() > colors.diff


def test_starting_from_the_live_frame_keeps_the_old_floor_only_under_the_car():
    colors = Colors(car_len=75.0, diff=18, marker=((20, 120, 140), (35, 255, 255)))
    live = scene(45, car_at=(640, 360))
    bg = Background(scene(20), colors, frame=live)
    assert (bg.image[100:200, 100:400] == 45).all()
    assert (bg.image[355:365, 625:655] == 20).all()


def test_the_closest_saved_background_is_picked(tmp_path):
    for name, v in (("background.png", 20), ("background_night.png", 60)):
        cv2.imwrite(str(tmp_path / name), scene(v))
    picked = load_background(tmp_path / "background.png", frame=scene(58))
    assert picked[0, 0, 0] == 60
