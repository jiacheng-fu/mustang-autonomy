"""Look at what the camera and the detector see.

Every command but `live` writes an image under data/frames/ and prints
numbers, so it works over a terminal and the images can be opened afterwards.

    python capture.py live                  # live window: detection, allowed area, where to tape
    python capture.py guide                 # save the tape guide as data/frames/tape_guide.jpg

    python capture.py list                  # one frame from each camera, to find the webcam
    python capture.py frame                 # save a frame; prints size, brightness, sharpness
    python capture.py background            # save the EMPTY track (no car, no feet in view)
    python capture.py check                 # run detection on a live frame, save an annotated copy
    python capture.py check --image data/frames/x.jpg
    python capture.py probe --image data/frames/x.jpg --at 640,360
                                            # HSV values around a pixel, for setting colour ranges
    python capture.py scale --p1 100,400 --p2 900,400 --metres 1.0
                                            # two points a known distance apart -> pixels per metre
    python capture.py carscale              # scale, camera height and tilt from the car's own size:
                                            # put the car somewhere off the tape and run it; repeat
                                            # at the centre and near each corner (5+ spots).
                                            # --reset starts over; --car-length-mm if measured
    python capture.py set --camera 1 --tape 95,80,60:125,255,255 --marker 20,120,140:35,255,255
                                            # store tuned values in vision.json (also --car-len,
                                            # --dark-v, --diff, --marker-ahead, --px-per-m)

Typical order: list, set --camera, frame, background, carscale at several
spots, then check with the car in view and adjust with probe and set until it
is found reliably. `scale` is the alternative to carscale when a tape measure
is in view; it gives a more exact scale but no camera height or tilt.
"""
import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from mustang.vision import BACKGROUND, Colors, foreground, load_background, marker_candidates, mask, perceive, scenery

FRAMES = BACKGROUND.parent


def grab(index, count=1):
    """`count` frames from a camera, after its auto-exposure has settled."""
    from mustang.camera import Camera

    cam = Camera(index)
    try:
        deadline = time.time() + 5
        while cam.read()[0] is None:
            if time.time() > deadline:
                sys.exit(f"camera {index} opened but gave no frames")
            time.sleep(0.05)
        cam.settle()
        frames = []
        for _ in range(count):
            frames.append(cam.read()[0].copy())
            time.sleep(0.07)
        return frames
    finally:
        cam.close()


def describe(frame):
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = frame.shape[:2]
    return (f"{w}x{h}, brightness {grey.mean():.0f}/255, "
            f"sharpness {cv2.Laplacian(grey, cv2.CV_64F).var():.0f} (higher is sharper), "
            f"{(grey > 250).mean():.1%} blown out")


def save(name, frame):
    FRAMES.mkdir(parents=True, exist_ok=True)
    path = FRAMES / name
    cv2.imwrite(str(path), frame)
    return path


def source(args, colors):
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"could not read {args.image}")
        return frame
    return grab(colors.camera)[0]


def cmd_list(args, colors):
    for i in range(5):
        try:
            frame = grab(i)[0]
        except (RuntimeError, SystemExit) as e:
            print(f"camera {i}: {e}")
            continue
        print(f"camera {i}: {describe(frame)} -> {save(f'camera{i}.jpg', frame)}")
    print("Open the images, then: python capture.py set --camera N")


def cmd_frame(args, colors):
    frame = grab(colors.camera)[0]
    name = args.name or time.strftime("frame_%Y%m%d_%H%M%S.jpg")
    print(f"{describe(frame)} -> {save(name, frame)}")


def cmd_background(args, colors):
    frames = grab(colors.camera, count=15)
    frame = np.median(np.stack(frames), axis=0).astype(np.uint8)
    print(f"{describe(frame)} -> {save(BACKGROUND.name, frame)}")
    print("Retake this whenever the camera, the tape or the lighting changes.")


def cmd_check(args, colors):
    frame = source(args, colors)
    background = None if args.no_background else load_background()
    if background is not None and background.shape != frame.shape:
        print(f"background is {background.shape[1]}x{background.shape[0]}, frame is "
              f"{frame.shape[1]}x{frame.shape[0]}: ignoring it, retake it")
        background = None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    fg = foreground(frame, background, colors.diff) if background is not None else None
    scene = perceive(frame, colors, background)

    out = frame.copy()
    out[scene.tape > 0] = (0, 255, 255)
    if fg is not None:
        out[fg > 0] = (0.5 * out[fg > 0] + (127, 0, 127)).astype(np.uint8)
    print(describe(frame))
    print(f"background: {'used' if background is not None else 'none'}"
          + (f", {(fg > 0).mean():.2%} of the frame differs from it" if fg is not None else ""))
    print(f"tape: {(scene.tape > 0).mean():.2%} of the frame")
    raw = int((mask(hsv, colors.marker) > 0).sum())
    cands = marker_candidates(hsv, colors, fg, scenery(background, colors) if fg is not None else None)
    lo, hi = colors.marker_min * colors.car_len**2, 0.25 * colors.car_len**2
    print(f"yellow: {raw} px in range; {len(cands)} blob(s) of sticker size ({lo:.0f} to {hi:.0f} px)")
    for (cx, cy), pts in cands:
        print(f"    blob at ({cx:.0f}, {cy:.0f}), {len(pts)} px")
        cv2.circle(out, (int(cx), int(cy)), int(0.9 * colors.car_len), (255, 255, 255), 1)
    if scene.pose:
        p = scene.pose
        tip = (int(p.x + colors.car_len * np.cos(p.heading)), int(p.y + colors.car_len * np.sin(p.heading)))
        cv2.arrowedLine(out, (int(p.x), int(p.y)), tip, (0, 0, 255), 2)
        print(f"car: centre ({p.x:.0f}, {p.y:.0f}), heading {np.degrees(p.heading):.0f} deg "
              "(0 = pointing right in the image, 90 = down)")
        view = cv2.resize(cv2.cvtColor(scene.view, cv2.COLOR_GRAY2BGR), (192, 192), interpolation=cv2.INTER_NEAREST)
        out[:192, -192:] = view  # what the controller sees: car at bottom centre, facing up
    else:
        print("car: NOT FOUND")
    print(f"annotated: {save('check.jpg', out)}")
    print("yellow = tape mask, purple = differs from background, white circle = search area, red arrow = car")


def cmd_probe(args, colors):
    frame = source(args, colors)
    x, y = (int(v) for v in args.at.split(","))
    r = args.size
    patch = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)
    if not len(patch):
        sys.exit("that point is outside the image")
    for i, name in enumerate("HSV"):
        print(f"{name}: min {patch[:, i].min():3d}  median {int(np.median(patch[:, i])):3d}  max {patch[:, i].max():3d}")
    print("OpenCV HSV: H is 0-179, S and V are 0-255. Ranges are written low:high, e.g. 95,80,60:125,255,255")


def cmd_scale(args, colors):
    (x1, y1), (x2, y2) = ([float(v) for v in p.split(",")] for p in (args.p1, args.p2))
    colors.px_per_m = float(np.hypot(x2 - x1, y2 - y1) / args.metres)
    colors.car_len = round(0.11 * colors.px_per_m, 1)
    colors.save()
    print(f"{colors.px_per_m:.0f} px per metre; car length set to {colors.car_len} px (saved to vision.json)")
    if colors.car_len < 30:
        print("The car is small in the frame. Heading gets noisy below about 30 px; move the camera closer if you can.")


def cmd_carscale(args, colors):
    import json

    from mustang import camcal

    shots_file = FRAMES.parent / "calib" / "camera_shots.json"
    if args.reset and shots_file.exists():
        shots_file.unlink()
        print("cleared earlier shots")
    background = load_background()
    if background is None:
        sys.exit("No empty-track frame yet. Clear the track and run: python capture.py background")
    frame = source(args, colors)
    if background.shape != frame.shape:
        sys.exit("The empty-track frame is a different size from the camera frame. Retake it.")
    length_m = (args.car_length_mm or camcal.CAR_LENGTH_M * 1000) / 1000
    fov = args.fov or camcal.FOV_DIAG_DEG
    shot = camcal.measure_car(frame, background, colors)
    if shot is None:
        sys.exit("Car not found. It must be fully in view, off the tape, with the yellow sticker visible. "
                 "If it is, the yellow range needs tuning first (capture.py probe on the sticker).")
    print(f"car at ({shot['x']:.0f}, {shot['y']:.0f}): {shot['length_px']:.1f} x {shot['width_px']:.1f} px")
    if not camcal.plausible(shot, length_m) and not args.force:
        sys.exit(f"That outline is not car-shaped (the car is about {length_m / camcal.CAR_WIDTH_M:.1f} times longer "
                 "than wide). A shadow, the tape or a hand is probably joined to it. Move the car and retry, "
                 "or pass --force. Not added.")
    shots = json.loads(shots_file.read_text()) if shots_file.exists() else []
    shots.append(shot)
    shots_file.parent.mkdir(parents=True, exist_ok=True)
    shots_file.write_text(json.dumps(shots, indent=1))

    r = camcal.fit(shots, frame.shape, length_m, fov)
    colors.px_per_m, colors.car_len = round(r["px_per_m"], 1), round(r["car_len_px"], 1)
    colors.cam_height_m, colors.cam_tilt_deg = round(r["cam_height_m"], 3), r["tilt_deg"] and round(r["tilt_deg"], 1)
    colors.save()
    (shots_file.parent / "camera.json").write_text(json.dumps({**r, "image": list(frame.shape[1::-1]), "shots_px": shots}, indent=1))

    print(f"{len(shots)} shot(s), assuming the car is {length_m * 1000:.0f} mm long and the lens sees {fov:.0f} degrees corner to corner")
    print(f"  scale at the centre: {r['px_per_m']:.0f} px per metre  (the car is {r['car_len_px']:.0f} px long)")
    print(f"  camera height: {r['cam_height_m']:.2f} m above the floor")
    if r["tilt_deg"] is None:
        print("  tilt: not measured yet. Add shots at the centre and near each corner (4 or more, spread out).")
    else:
        side = ["right", "bottom", "left", "top"][int(((r["near_side_deg"] + 45) % 360) // 90)]
        print(f"  tilt: {r['tilt_deg']:.1f} degrees from straight down; the floor is nearest the camera toward the {side} "
              f"of the image; scale differs by {r['scale_variation']:.0%} across the frame")
        if r["tilt_deg"] > 5:
            print(f"  That is a lot. The driving code assumes one scale everywhere, so aim the camera more toward "
                  f"the {side} of the image, retake the background, and redo this with --reset.")
    if r["scatter"] is not None:
        print(f"  shots disagree by {r['scatter']:.1%}" + ("" if r["scatter"] < 0.04 else
              ". That is high: one of them probably caught a shadow. Use --reset and repeat."))
    if r["car_len_px"] < 30:
        print("  The car is small in the frame. Heading gets noisy below about 30 px; lower the camera if you can.")
    print("saved to vision.json and data/calib/camera.json")


def turning_radius_px():
    """Full-lock turning radius in camera pixels, as autocal.py last measured it, else None."""
    import json
    state = BACKGROUND.parent.parent / "calib" / "autocal_state.json"
    if state.exists():
        r = json.loads(state.read_text()).get("radii_px", {})
        if r:
            return float(max(r.values()))
    return None


def draw_guide(img, arena, guide, colors):
    """The allowed area (green) and the loop to lay the tape along (cyan), with notes."""
    cv2.polylines(img, [arena.polygon], True, (0, 160, 0), 1)
    lines = []
    if guide:
        cx, cy, a, b = guide
        cv2.ellipse(img, (int(cx), int(cy)), (int(a), int(b)), 0, 0, 360, (255, 255, 0), 3)
        bend = min(a, b) ** 2 / max(a, b)
        lines.append(f"tape guide: centre ({cx:.0f}, {cy:.0f}), {2 * a:.0f} x {2 * b:.0f} px")
        r = turning_radius_px()
        if r:
            lines.append(f"tightest bend {bend:.0f} px = {bend / r:.1f}x the car's turning radius ({r:.0f} px)")
        if colors.px_per_m:
            lines.append(f"about {2 * a / colors.px_per_m * 100:.0f} cm across at the provisional scale")
    else:
        lines.append("no room for a tape loop in the allowed area")
    return lines


def text(img, s, y, colour=(255, 255, 255)):
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)


def fitted_tape(frame, colors):
    """The tape seen, as an ellipse ((cx, cy), (w, h), angle), or None."""
    tape = mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), colors.tape)
    tape = cv2.morphologyEx(tape, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(tape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h, w = frame.shape[:2]
    contours = [c for c in contours if cv2.contourArea(c) > 0.002 * w * h or cv2.arcLength(c, True) > 0.3 * w]
    if not contours:
        return tape, None
    pts = np.vstack(contours)
    return tape, (cv2.fitEllipse(pts) if len(pts) >= 5 else None)


def cmd_guide(args, colors):
    from mustang.arena import Arena
    frame = source(args, colors)
    arena = Arena.load(size=(frame.shape[1], frame.shape[0]))
    out = np.clip(frame.astype(np.float32) * (100.0 / max(frame.mean(), 1.0)), 0, 255).astype(np.uint8)
    lines = draw_guide(out, arena, arena.tape_guide(), colors)
    for i, s in enumerate(lines):
        text(out, s, 26 + 24 * i)
        print(s)
    print(f"-> {save('tape_guide.jpg', out)} (brightened; cyan: lay the tape roughly along it, "
          f"any smooth loop of about that size inside the green line works)")


def cmd_live(args, colors):
    """A window with the camera, what is detected, the allowed area and the tape guide.
    Keys: t tape pixels, g guide, b brighten, s save a snapshot, q or Esc quit."""
    from mustang.arena import Arena
    from mustang.camera import Camera
    from mustang.vision import Background
    cam = Camera(colors.camera)
    cam.settle()
    first = cam.read()[0]
    saved = load_background(frame=first)
    bg = Background(saved, colors, frame=first) if saved is not None else None
    arena = Arena.load(size=(first.shape[1], first.shape[0]))
    guide = arena.tape_guide()
    show = {"t": False, "g": True, "b": True}
    seen, last = [], 0.0
    win = "camera - t tape, g guide, b brighten, s snapshot, q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    try:
        while True:
            frame, stamp = cam.read()
            if stamp == last:
                if (cv2.waitKey(5) & 0xFF) in (27, ord("q")):
                    break
                continue
            last = stamp
            pose = perceive(frame, colors, bg.image if bg is not None else None).pose
            if bg is not None:
                bg.update(frame, pose)
            seen = (seen + [pose is not None])[-90:]
            out = frame
            if show["b"]:
                out = np.clip(frame.astype(np.float32) * (100.0 / max(frame.mean(), 1.0)), 0, 255).astype(np.uint8)
            else:
                out = frame.copy()
            lines = [f"brightness {frame.mean():.0f}/255   car found in {np.mean(seen):.0%} of the last "
                     f"{len(seen)} frames" + (f"   view changed {bg.changed:.0%}" if bg is not None else "")]
            if show["g"]:
                lines += draw_guide(out, arena, guide, colors)
            tape, fit = fitted_tape(frame, colors)
            if show["t"]:
                out[tape > 0] = (0.5 * out[tape > 0] + (127, 0, 127)).astype(np.uint8)
                lines.append("tape: " + (f"loop centre ({fit[0][0]:.0f}, {fit[0][1]:.0f}), "
                                         f"{fit[1][0]:.0f} x {fit[1][1]:.0f} px" if fit else "none found"))
            if fit and show["t"]:
                cv2.ellipse(out, fit, (255, 0, 255), 2)
            if pose:
                L = colors.car_len
                tip = (int(pose.x + L * np.cos(pose.heading)), int(pose.y + L * np.sin(pose.heading)))
                cv2.circle(out, (int(pose.x), int(pose.y)), int(0.6 * L), (0, 255, 0), 2)
                cv2.arrowedLine(out, (int(pose.x), int(pose.y)), tip, (0, 0, 255), 3, tipLength=0.3)
            for i, s in enumerate(lines):
                text(out, s, 26 + 24 * i)
            cv2.imshow(win, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if chr(key) in show:
                show[chr(key)] = not show[chr(key)]
            if key == ord("s"):
                print(f"-> {save(time.strftime('live_%Y%m%d_%H%M%S.jpg'), frame)}")
    finally:
        cam.close()
        cv2.destroyAllWindows()


def cmd_set(args, colors):
    def rng(text):
        lo, hi = text.split(":")
        return [[int(v) for v in lo.split(",")], [int(v) for v in hi.split(",")]]

    for name in ("tape", "marker"):
        if getattr(args, name):
            setattr(colors, name, rng(getattr(args, name)))
    for name in ("camera", "car_len", "dark_v", "diff", "marker_ahead", "px_per_m"):  # noqa: the simple numeric fields
        if getattr(args, name) is not None:
            setattr(colors, name, getattr(args, name))
    colors.save()
    print("vision.json:", asdict(colors))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["live", "guide", "list", "frame", "background", "check", "probe", "scale",
                                        "carscale", "set"])
    ap.add_argument("--image", help="use a saved image instead of the live camera")
    ap.add_argument("--name", help="file name for `frame`")
    ap.add_argument("--no-background", action="store_true")
    ap.add_argument("--at", help="x,y for `probe`")
    ap.add_argument("--size", type=int, default=4, help="half-width of the probe patch")
    ap.add_argument("--p1"), ap.add_argument("--p2"), ap.add_argument("--metres", type=float)
    ap.add_argument("--reset", action="store_true", help="carscale: forget earlier shots")
    ap.add_argument("--force", action="store_true", help="carscale: keep a shot that does not look car-shaped")
    ap.add_argument("--car-length-mm", type=float, help="carscale: the car's length measured with a ruler")
    ap.add_argument("--fov", type=float, help="carscale: lens field of view, degrees corner to corner (default 55, Logitech C270)")
    ap.add_argument("--tape"), ap.add_argument("--marker")
    ap.add_argument("--camera", type=int), ap.add_argument("--car-len", type=float)
    ap.add_argument("--dark-v", type=int), ap.add_argument("--diff", type=int)
    ap.add_argument("--marker-ahead", type=float), ap.add_argument("--px-per-m", type=float)
    args = ap.parse_args()
    for cmd, needs in (("probe", ["at"]), ("scale", ["p1", "p2", "metres"])):
        if args.command == cmd and any(getattr(args, n) is None for n in needs):
            ap.error(f"{cmd} needs " + ", ".join("--" + n for n in needs))
    globals()["cmd_" + args.command](args, Colors.load())
