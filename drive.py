"""Main loop: camera -> perception -> controller -> car.

    python drive.py --no-car --seconds 10                    # detection only, prints how often the car was found
    python drive.py --controller teleop --record data/run1   # drive by hand, log demonstrations
    python drive.py --controller line                        # classical line follower
    python drive.py --controller nn --weights data/models/driving_net.pt

Esc quits. The car is stopped whenever it is not visible to the camera
(except in teleop), and on exit.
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
from mustang.vision import Colors, load_background, perceive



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
    ap.add_argument("--speed", type=float, default=0.5)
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
        "teleop": lambda: Teleop(args.speed),
        "line": lambda: LineFollower(args.speed),
        "nn": lambda: NeuralPolicy(args.weights, args.speed),
    }[args.controller]()
    colors = Colors.load()
    background = None if args.no_background else load_background()
    print(f"detection: {'tuned values from vision.json' if colors != Colors() else 'default values'}, "
          f"{'with' if background is not None else 'no'} empty-track frame")
    camera = Camera(colors.camera if args.camera is None else args.camera, exposure=args.exposure)
    views, actions, poses = [], [], []
    last_stamp = 0.0
    stats = {"frames": 0, "found": 0, "start": time.perf_counter()}

    async def loop(car):
        nonlocal last_stamp, background
        while not down("esc") and not (args.seconds and time.perf_counter() - stats["start"] > args.seconds):
            frame, stamp = camera.read()
            if frame is None or stamp == last_stamp:
                await asyncio.sleep(0.002)
                continue
            last_stamp = stamp
            if background is not None and background.shape != frame.shape:
                print("empty-track frame is a different size from the camera frame; ignoring it")
                background = None
            scene = perceive(frame, colors, background)
            stats["frames"] += 1
            stats["found"] += scene.pose is not None
            steer, throttle = controller.act(scene)
            if scene.pose is None and args.controller != "teleop":
                steer, throttle = 0, 0.0
            if car:
                car.set(steer, throttle)
            if args.record and scene.view is not None and throttle != 0:
                views.append(scene.view)
                actions.append((steer, int(np.sign(throttle))))
                poses.append((scene.pose.x, scene.pose.y, scene.pose.heading, time.time()))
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
        if args.record and views:
            out = Path(args.record)
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "log.npz", views=np.array(views), actions=np.array(actions),
                                poses=np.array(poses))
            print(f"saved {len(views)} samples to {out / 'log.npz'}")


if __name__ == "__main__":
    asyncio.run(main())
