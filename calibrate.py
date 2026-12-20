"""Scripted moves that measure the car from the overhead camera.

    python calibrate.py                         # every move, one at a time
    python calibrate.py --only straight,circle  # a subset
    python calibrate.py --analyze data/calib    # re-print results, no car needed

Each move: put the car down in view with room ahead of it, press Space, and it
runs for a few seconds. The car is stopped early if it gets near the edge of
the frame or is lost for more than a few ticks. Esc stops everything.

Needs working car detection first (`python capture.py check` finds the car). Someone has to stand by
to catch the car: it does not follow the track during these moves.

Logs go to data/calib/<move>.npz and the numbers to data/calib/summary.json.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from mustang.calib import summarize
from mustang.protocol import PERIOD

REST = 0.6  # seconds of neutral logged before each move, for the delay measurement


def moves(throttles, speed):
    """Name -> (seconds, command(tick) -> (steer, throttle)). Ticks are 40 ms."""
    out = {}
    for th in throttles:
        out[f"straight_{th:.2f}"] = (2.0, lambda k, th=th: (0, th))
    for name, s in (("left", -1), ("right", 1)):
        out[f"circle_{name}"] = (6.0, lambda k, s=s: (s, speed))
    for on in (1, 2, 3):  # full lock for `on` ticks of every 4
        out[f"pulse_{on * 25}"] = (6.0, lambda k, on=on: (1 if k % 4 < on else 0, speed))
    # Straight for a second, then full right: how long the steering takes to bite.
    out["step_right"] = (3.0, lambda k: (1 if k >= 25 else 0, speed))
    return out


async def run_move(name, seconds, command, car, camera, perceive, down, margin, lost_limit):
    rows, lost, last_stamp, pose = [], 0, 0.0, None
    ticks = int((REST + seconds) / PERIOD)
    rest_ticks = int(REST / PERIOD)
    t0 = time.perf_counter()
    reason = "finished"
    for k in range(ticks):
        steer, throttle = (0, 0.0) if k < rest_ticks else command(k - rest_ticks)
        car.set(steer, throttle)
        frame, stamp = camera.read()
        if frame is not None and stamp != last_stamp:
            last_stamp = stamp
            pose = perceive(frame).pose
            lost = 0 if pose else lost + 1
            h, w = frame.shape[:2]
            row = (stamp - t0, pose.x, pose.y, pose.heading) if pose else (stamp - t0, np.nan, np.nan, np.nan)
            rows.append(row + (steer, throttle))
            if pose and not (margin < pose.x < w - margin and margin < pose.y < h - margin):
                reason = "near the edge of the frame"
                break
        if lost > lost_limit:
            reason = "car not detected"
            break
        if down("esc"):
            reason = "Esc"
            break
        await asyncio.sleep(max(0.0, t0 + (k + 1) * PERIOD - time.perf_counter()))
    car.stop()
    a = np.array(rows, float).reshape(-1, 6)
    run = dict(t=a[:, 0], x=a[:, 1], y=a[:, 2], heading=a[:, 3], steer=a[:, 4], throttle=a[:, 5])
    print(f"  {name}: stopped ({reason}), {len(rows)} frames")
    return run, reason


def report(results):
    for name, r in results.items():
        u = r["unit"]
        parts = [f"seen {r['detected']:.0%}"]
        if "speed" in r:
            parts.append(f"speed {r['speed']:.3g} {u}/s")
        if "delay_s" in r:
            parts.append(f"delay {r['delay_s'] * 1000:.0f} ms")
        if "radius" in r:
            parts.append(f"radius {r['radius']:.3g} {u}")
        print(f"{name:16s} " + ", ".join(parts))


def analyze(folder, px_per_m):
    folder = Path(folder)
    results = {p.stem: summarize(dict(np.load(p)), px_per_m) for p in sorted(folder.glob("*.npz"))}
    if not results:
        print(f"no runs in {folder}")
        return
    report(results)
    (folder / "summary.json").write_text(json.dumps(results, indent=2))


async def main(args):
    # Imported here so --analyze works on a machine with no camera or Bluetooth.
    from mustang.camera import Camera
    from mustang.car import Car
    from mustang.keys import down
    from mustang.vision import Colors, load_background, perceive as _perceive

    colors, background = Colors.load(), load_background()

    def perceive(frame):
        ok = background is not None and background.shape == frame.shape
        return _perceive(frame, colors, background if ok else None)

    if args.px_per_m is None:
        args.px_per_m = colors.px_per_m
    if args.camera is None:
        args.camera = colors.camera

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = moves(args.throttles, args.speed)
    if args.only:
        todo = {n: m for n, m in todo.items() if any(n.startswith(p) for p in args.only.split(","))}
    camera = Camera(args.camera)
    try:
        async with Car(args.address) as car:
            for name, (seconds, command) in todo.items():
                print(f"{name}: place the car, then press Space (S skips, Esc quits)")
                while not down("space", "s", "esc"):
                    await asyncio.sleep(0.02)
                if down("esc"):
                    break
                if down("s"):
                    await asyncio.sleep(0.4)
                    continue
                frame, _ = camera.read()
                if frame is None or perceive(frame).pose is None:
                    print("  car not detected, skipping")
                    await asyncio.sleep(0.4)
                    continue
                run, reason = await run_move(name, seconds, command, car, camera, perceive, down,
                                             args.margin, args.lost_limit)
                np.savez_compressed(out / f"{name}.npz", **run)
                if reason == "Esc":
                    break
    finally:
        camera.close()
    analyze(out, args.px_per_m)
    print(f"logs are in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze", metavar="DIR", help="only re-compute results from saved runs")
    ap.add_argument("--only", help="comma-separated name prefixes: straight, circle, pulse, step")
    ap.add_argument("--throttles", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    ap.add_argument("--speed", type=float, default=0.5, help="throttle for the turning moves")
    ap.add_argument("--px-per-m", type=float, help="camera pixels per metre; defaults to vision.json, else results stay in pixels")
    ap.add_argument("--margin", type=int, default=90, help="stop this many pixels from the frame edge")
    ap.add_argument("--lost-limit", type=int, default=5, help="stop after this many frames without the car")
    ap.add_argument("--camera", type=int, help="defaults to the one in vision.json")
    ap.add_argument("--address")
    ap.add_argument("--out", default="data/calib")
    args = ap.parse_args()
    if args.analyze:
        from mustang.vision import Colors

        analyze(args.analyze, args.px_per_m or Colors.load().px_per_m)
    else:
        asyncio.run(main(args))
