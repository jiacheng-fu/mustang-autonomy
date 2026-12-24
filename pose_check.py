"""Try the learned car finder on the camera or a recording. Nothing is sent to the car.

    python pose_check.py --seconds 30             # live camera, next to the colour detector
    python pose_check.py --video data/video/track_1218_03.mp4
    python pose_check.py --seconds 30 --no-colour # the network alone

Prints how often each finder saw the car, how far apart their answers are, and
how long the network takes per frame. Saves annotated frames (network green,
colour detector red) to data/frames/pose_check_*.jpg: the first frame, the
frame where the two disagree most, and one where only one of them saw the car.
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np

from mustang.posenet import PoseTracker
from mustang.vision import Background, Colors, load_background, perceive

OUT = Path(__file__).parent / "data" / "frames"


def arrow(img, x, y, heading, colour):
    cv2.circle(img, (int(x), int(y)), 45, colour, 2)
    cv2.line(img, (int(x), int(y)), (int(x + 70 * math.cos(heading)), int(y + 70 * math.sin(heading))), colour, 2)


def frames(args, colors):
    """Yields camera frames, live or from a file."""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok or (args.seconds and n >= args.seconds * 30):
                return
            n += 1
            if n % args.every == 0:
                yield frame
        return
    from mustang.camera import Camera
    camera = Camera(colors.camera if args.camera is None else args.camera)
    camera.settle()
    start, last = time.perf_counter(), None
    try:
        while time.perf_counter() - start < (args.seconds or 30):
            frame, stamp = camera.read()
            if frame is None or stamp == last:
                time.sleep(0.002)
                continue
            last = stamp
            yield frame
    finally:
        camera.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="data/models/pose_net.pt")
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--every", type=int, default=1, help="with --video, use every Nth frame")
    ap.add_argument("--no-colour", action="store_true", help="skip the colour detector")
    ap.add_argument("--device")
    args = ap.parse_args()

    colors = Colors.load()
    tracker = PoseTracker(args.weights, device=args.device)
    print(f"network on {tracker.device}")
    background, n = None, 0
    net_found = col_found = both = 0
    took, apart, turned = [], [], []
    worst, saved = -1.0, set()

    for frame in frames(args, colors):
        if n == 0 and not args.no_colour:
            first = load_background(frame=frame)
            background = Background(first, colors, frame=frame) if first is not None else None
        n += 1
        began = time.perf_counter()
        net = tracker(frame)
        took.append(time.perf_counter() - began)
        col = None
        if not args.no_colour:
            image = background.image if background is not None and background.image.shape == frame.shape else None
            col = perceive(frame, colors, image).pose
            if background is not None and image is not None:
                background.update(frame, col)
        net_found += net is not None
        col_found += col is not None

        def save(name):
            img = frame.copy()
            if col:
                arrow(img, col.x, col.y, col.heading, (0, 0, 255))
            if net:
                arrow(img, net[0], net[1], net[2], (0, 255, 0))
                cv2.putText(img, f"{net[3]:.2f}", (int(net[0]) + 50, int(net[1])), 0, 0.8, (0, 255, 0), 2)
            OUT.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / f"pose_check_{name}.jpg"), img)
            saved.add(name)

        if n == 1:
            save("first")
        if net and col:
            both += 1
            d = math.hypot(net[0] - col.x, net[1] - col.y)
            a = abs(math.atan2(math.sin(net[2] - col.heading), math.cos(net[2] - col.heading)))
            apart.append(d)
            turned.append(math.degrees(a))
            if d > worst:
                worst = d
                save("furthest_apart")
        elif net and not col and not args.no_colour and "network_only" not in saved:
            save("network_only")
        elif col and not net and "colour_only" not in saved:
            save("colour_only")

    if not n:
        raise SystemExit("no frames")
    ms = np.array(took[3:] or took) * 1000
    print(f"{n} frames; network: {ms.mean():.1f} ms per frame (slowest {ms.max():.0f} ms)")
    print(f"network saw the car in {net_found / n:.1%} of frames", end="")
    if args.no_colour:
        print()
    else:
        print(f", colour detector in {col_found / n:.1%}")
        if both:
            print(f"where both saw it ({both} frames): {np.median(apart):.1f} px apart (median), "
                  f"95% within {np.percentile(apart, 95):.1f} px; headings {np.median(turned):.1f} degrees apart "
                  f"(median), 90% within {np.percentile(turned, 90):.1f}")
    print("saved: " + ", ".join(f"data/frames/pose_check_{s}.jpg" for s in sorted(saved)))


if __name__ == "__main__":
    main()
