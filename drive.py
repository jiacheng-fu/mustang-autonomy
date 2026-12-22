"""Main loop: camera -> perception -> controller -> car.

    python drive.py --no-car --seconds 10                    # detection only, prints how often the car was found
    python drive.py --controller teleop --record data/run1   # drive by hand (arrow keys), log demonstrations
    python drive.py --controller line                        # classical line follower
    python drive.py --controller nn --weights data/models/driving_net.pt

Esc quits. The car is stopped whenever it is not visible to the camera
(except in teleop), and on exit. Starts from rest get a brief kick with the
wheels straight, because the car is too weak to pull away gently (see car.py).

With --record, every camera frame where the car was found also goes to
<run>/frames at five a second (640x360 JPEG), with its pose in log.npz, for
training a pose tracker later.
"""
import argparse
import asyncio
import time
from pathlib import Path

import cv2
import numpy as np

from mustang.camera import Camera
from mustang.car import Car
from mustang.keys import down
from mustang.controllers import LineFollower, NeuralPolicy, Teleop
from mustang.protocol import PERIOD
from mustang.vision import Background, Colors, load_background, perceive

FRAME_EVERY = 0.2  # seconds between full frames saved with --record



def overlay(frame, scene, steer, throttle):
    out = frame.copy()
    out[scene.tape > 0] = (0, 255, 255)
    if scene.pose:
        p = scene.pose
        tip = (int(p.x + 40 * np.cos(p.heading)), int(p.y + 40 * np.sin(p.heading)))
        cv2.arrowedLine(out, (int(p.x), int(p.y)), tip, (0, 0, 255), 2)
    label = f"steer {steer:+d}  throttle {throttle:+.2f}  {'car ok' if scene.pose else 'CAR NOT FOUND'}"
    cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["teleop", "line", "nn"], default="teleop")
    ap.add_argument("--weights", default="data/models/driving_net.pt")
    ap.add_argument("--speed", type=float, default=0x2A / 0x50,
                    help="cruising throttle as a fraction of 0x50; the default 0.525 is 0x2A, about the "
                         "slowest that keeps the car rolling")
    ap.add_argument("--wasd", action="store_true", help="teleop also takes WASD, not just the arrow keys")
    ap.add_argument("--camera", type=int, help="camera index; defaults to the one in vision.json")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--address", help="BLE address; scans for the car if omitted")
    ap.add_argument("--record", help="directory to save car's-eye views and actions")
    ap.add_argument("--no-car", action="store_true", help="perception only, nothing is sent")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seconds", type=float, help="stop by itself after this long")
    ap.add_argument("--no-background", action="store_true", help="ignore the saved empty-track frame")
    args = ap.parse_args()

    controller = {
        "teleop": lambda: Teleop(args.speed, letters=args.wasd),
        "line": lambda: LineFollower(args.speed),
        "nn": lambda: NeuralPolicy(args.weights, args.speed),
    }[args.controller]()
    colors = Colors.load()
    camera = Camera(colors.camera if args.camera is None else args.camera, exposure=args.exposure)
    waited = camera.settle()
    first = camera.read()[0]
    saved = None if args.no_background or first is None else load_background(frame=first)
    background = Background(saved, colors, frame=first) if saved is not None else None
    print(f"detection: {'tuned values from vision.json' if colors != Colors() else 'default values'}, "
          f"{'with' if background is not None else 'no'} empty-track frame; camera settled in {waited:.1f} s")
    views, actions, poses = [], [], []
    frame_log, track = [], []  # (time, file, x, y, heading) of saved frames; recent (time, x, y)
    frames_dir = Path(args.record) / "frames" if args.record else None
    if frames_dir:
        frames_dir.mkdir(parents=True, exist_ok=True)
    last_stamp, last_saved = 0.0, 0.0
    stats = {"frames": 0, "found": 0, "start": time.perf_counter()}

    async def loop(car):
        nonlocal last_stamp, last_saved, background
        while not down("esc") and not (args.seconds and time.perf_counter() - stats["start"] > args.seconds):
            frame, stamp = camera.read()
            if frame is None or stamp == last_stamp:
                await asyncio.sleep(0.002)
                continue
            last_stamp = stamp
            if background is not None and background.image.shape != frame.shape:
                print("empty-track frame is a different size from the camera frame; ignoring it")
                background = None
            scene = perceive(frame, colors, background.image if background is not None else None)
            if background is not None:
                background.update(frame, scene.pose)
            # Whether the car is rolling, from the last 0.3 s of poses: decides the start kick.
            if scene.pose:
                track.append((stamp, scene.pose.x, scene.pose.y))
            while track and stamp - track[0][0] > 0.3:
                track.pop(0)
            moving = None
            if len(track) >= 4 and track[-1][0] - track[0][0] > 0.15:
                moving = np.hypot(track[-1][1] - track[0][1], track[-1][2] - track[0][2]) \
                    / (track[-1][0] - track[0][0]) > 25.0
            stats["frames"] += 1
            stats["found"] += scene.pose is not None
            steer, throttle = controller.act(scene)
            if scene.pose is None and args.controller != "teleop":
                steer, throttle = 0, 0.0
            if car:
                car.moving = moving
                car.set(steer, throttle)
            if args.record and scene.view is not None and throttle != 0:
                views.append(scene.view)
                actions.append((steer, int(np.sign(throttle))))
                poses.append((scene.pose.x, scene.pose.y, scene.pose.heading, time.time()))
            if frames_dir and scene.pose and stamp - last_saved >= FRAME_EVERY:
                last_saved = stamp
                name = f"{len(frame_log):06d}.jpg"
                cv2.imwrite(str(frames_dir / name), cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_log.append((time.time(), len(frame_log), scene.pose.x, scene.pose.y, scene.pose.heading,
                                  steer, throttle))
            if not args.no_preview:
                cv2.imshow("drive", overlay(frame, scene, steer, throttle))
                cv2.waitKey(1)
            await asyncio.sleep(PERIOD / 4)

    try:
        if args.no_car:
            await loop(None)
        else:
            async with Car(args.address) as car:
                await loop(car)
    finally:
        camera.close()
        cv2.destroyAllWindows()
        if stats["frames"]:
            took = time.perf_counter() - stats["start"]
            print(f"{stats['frames']} frames in {took:.0f} s ({stats['frames'] / took:.0f} per second), "
                  f"car found in {stats['found'] / stats['frames']:.0%} of them")
        if args.record and (views or frame_log):
            out = Path(args.record)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "log.npz", views=np.array(views), actions=np.array(actions),
                                poses=np.array(poses), frames=np.array(frame_log).reshape(-1, 7))
            print(f"saved {len(views)} samples and {len(frame_log)} frames to {out}")
            print("frames columns: unix time, frames/<index>.jpg, x, y, heading (full-size pixels, "
                  "radians), steer, throttle")


if __name__ == "__main__":
    asyncio.run(main())
