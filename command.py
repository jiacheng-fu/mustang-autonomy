"""Tell the car where to go in words.

    python command.py "go to the mug, then the shoe" --look     # camera only: what it understood and found
    python command.py "go to the mug, then the shoe"            # and drive there
    python command.py "go to the mug, then the shoe" --sim --frame data/frames/now.jpg
    python command.py "go to the mug, then the shoe" --sim --objects "mug:400,300,30;shoe:900,450,40"

A small language model lists the objects in the order to visit (mustang/language.py). An
open-vocabulary detector finds each in the camera frame from its name. The car then drives to
each in turn through autocal.py's driving loop, so every check there applies: it
stays inside the allowed area of arena.json, never drives blind, and stops for Esc, Ctrl+C or a
STOP file. The objects are cut out of the allowed area, so it will not drive into them, and a
visit ends with the car's nose a little short of the object.

Needs `pip install transformers scipy` on top of requirements.txt; the models (about 7 GB)
download on first use. --rules skips the language model and takes objects in the order they
are mentioned.

Put the objects down inside the allowed area, a car length or more from its edge and from each
other, before starting. Nothing yellow: the car is found by its yellow sticker.
"""
import argparse
import asyncio
import json
import math
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import autocal
from mustang import language
from mustang.arena import Arena, wrap

KEEP_OFF = 40.0   # the bumper stays this far from an object's edge (px)
WIDE = 45.0       # arcs are planned this much further clear again, where there is a choice (px)
ARRIVE = 100.0    # a visit is done when the car will come to rest with its bumper this close (px)


def around(s, tx, ty, done):
    """A choose() for Session._reversing that looks two arcs ahead, so it can go round things.

    autocal's own nav_choose steers straight at the target, which is right on an empty floor.
    With objects on it, the side it wants to turn to can be blocked while the other way round is
    open. Here every pair of full-lock or straight arcs that stays inside the area is scored by
    what is left to do at its end: the distance to the target plus the turn still needed.
    """
    a = s.arena
    state = {"steer": 0}

    def left(x, y, h):
        return math.hypot(tx - x, ty - y) + 0.6 * a.radii[1] * abs(wrap(math.atan2(ty - y, tx - x) - h))

    def end(x, y, h, steer, d, length):
        px, py, ph = a.arc(x, y, h, steer, d, length, n=2)
        return px[-1], py[-1], ph[-1]

    def forward(pose, first):
        """(what is left after the best plan, its first steer), or None if nothing forward is safe."""
        best = None
        safe = [s1 for s1 in (0, 1, -1) if s.can_drive(pose, s1, 1, first)]
        # Prefer arcs with room to spare: the stop check is the last line, not the plan.
        roomy = [s1 for s1 in safe if a.feasible(pose.x, pose.y, pose.heading, s1, 1, first + 70, margin=WIDE)]
        for s1 in roomy or safe:
            x1, y1, h1 = end(pose.x, pose.y, pose.heading, s1, 1, first)
            options = [left(x1, y1, h1) + 60]                      # or stop there
            for s2 in (0, 1, -1):
                for more in (120, 260):
                    if a.feasible(x1, y1, h1, s2, 1, more, margin=10):
                        options.append(left(*end(x1, y1, h1, s2, 1, more)))
            cost = min(options) - 15 * (s1 == state["steer"])       # do not flutter between equals
            if best is None or cost < best[0]:
                best = (cost, s1)
        return best

    def choose(pose, d, leg):
        if done(pose, d):
            return "done"
        first = s.stop_dist() + 30
        now = left(pose.x, pose.y, pose.heading)
        plan = forward(pose, first)
        if d > 0:
            if plan is None or plan[0] > now + 20:    # nothing safe, or only ways that make it worse
                return None
            state["steer"] = plan[1]
            return plan[1], autocal.CRUISE
        # Backing up: until going forward gets somewhere, and not further than a car length or so.
        if leg > 40 and plan is not None and plan[0] < now - 80:
            return None
        if leg > 260:
            return None
        best = None
        for s1 in (0, 1, -1):
            if s.can_drive(pose, s1, -1, first):
                cost = left(*end(pose.x, pose.y, pose.heading, s1, -1, first)) - 15 * (s1 == state["steer"])
                if best is None or cost < best[0]:
                    best = (cost, s1)
        if best is None:
            return None
        state["steer"] = best[1]
        return best[1], -autocal.CRUISE
    return choose


async def go_near(s, x, y, reach, tries=3):
    """Drive until the car will come to rest within `reach` px of (x, y). Like Session.go_to."""
    def done(pose, d):
        px, py, _ = s.coast_pose(pose, d)
        return math.hypot(px - x, py - y) < reach or math.hypot(pose.x - x, pose.y - y) < reach - 40

    for _ in range(tries):
        policy, st = s._reversing(around(s, x, y, done))
        reason, _ = await s.run(f"to ({x:.0f},{y:.0f})", policy, 40)
        if reason == "done" and st["flips"] <= 14:
            return True
        s.log(f"  getting to ({x:.0f}, {y:.0f}) stopped: {reason}"
              + (f" after {st['flips']} direction changes" if st["flips"] else ""))
        await s.recover(reason)
    return False


def visit(order, look, out):
    """The session step: find the objects, then drive to each in order.

    look(session) -> {name: (x, y, radius, score)}. Results go to <out>/command.json.
    """
    async def follow(s):
        await s.stop(0.3)
        found = look(s)
        results = []
        for name in dict.fromkeys(order):
            if name in found:
                x, y, r, score = found[name]
                s.log(f"found {name} at ({x:.0f}, {y:.0f}), radius {r:.0f} px, score {score:.2f}")
            else:
                s.log(f"did not find {name}: skipping it")
        open_floor = s.arena
        s.arena = open_floor.with_obstacles([v[:3] for v in found.values()], KEEP_OFF)
        try:
            for name in order:
                if name not in found:
                    results.append(dict(name=name, found=False, reached=False))
                    continue
                x, y, r, _ = found[name]
                reach = r + s.arena.look + ARRIVE
                s.log(f"step: to the {name}")
                for _ in range(3):   # the car often stops short of where its coasting was expected to end
                    ok = await go_near(s, x, y, reach)
                    pose = await s.settle()
                    gap = None if pose is None else math.hypot(pose.x - x, pose.y - y) - r - s.arena.look
                    # The drive gives up when the checks refuse to go nearer; close enough still counts.
                    reached = gap is not None and gap < ARRIVE + 30
                    if reached or not ok:
                        break
                s.log(f"  {'reached' if reached else 'did not reach'} the {name}"
                      + (f": bumper {gap:.0f} px from it" if gap is not None else ": car not seen")
                      + ("" if ok or not reached else " (as near as the checks allow)"))
                results.append(dict(name=name, found=True, reached=bool(reached), gap_px=gap, t=s.now()))
                if reached:
                    s.last_success = s.now()
        finally:
            s.arena = open_floor
            (out / "command.json").write_text(json.dumps(dict(order=order, found=found, results=results), indent=1))
    return follow


def simulate(order, found, start=None, arena=None, out=None, echo=True):
    """The command against autocal's simulated car and camera. Returns results and the closest
    the car's centre came to an object's edge or the edge of the area (px, negative: crossed it)."""
    arena = arena or Arena.load()
    out = Path(out or tempfile.mkdtemp(prefix="command_sim_"))
    out.mkdir(parents=True, exist_ok=True)
    x, y, deg = start or (*arena.centre, 0.0)
    clock = autocal.VirtualClock()
    # The simulated car keeps score against the area with the objects cut out.
    car = autocal.SimCar(arena.with_obstacles([v[:3] for v in found.values()], 0.0), x, y, math.radians(deg))
    log = autocal.Log(out / "session.log", clock, echo)
    s = autocal.Session(autocal.SimClient(car, clock), autocal.SimVision(car, clock), arena, clock, log, out,
                        autocal.moves(arena))
    asyncio.run(autocal.session(s, [visit(order, lambda s: found, out)], 1))
    done = json.loads((out / "command.json").read_text())
    return dict(results=done["results"], min_room=car.min_room, seconds=clock.now(), out=out)


def parse_objects(text):
    """"mug:400,300,30;shoe:900,450,40" -> {name: (x, y, radius, score)}."""
    found = {}
    for item in text.split(";"):
        name, numbers = item.split(":")
        x, y, r = (float(v) for v in numbers.split(","))
        found[name.strip()] = (x, y, r, 1.0)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("text", help="what the car should do, in words")
    ap.add_argument("--look", action="store_true", help="say what was understood and found; send nothing to the car")
    ap.add_argument("--rules", action="store_true", help="no language model: objects in the order mentioned")
    ap.add_argument("--model", default=language.PARSER,
                    help="language model (Qwen/Qwen2.5-1.5B-Instruct is half the size and a little worse)")
    ap.add_argument("--threshold", type=float, default=0.1, help="detector score an object needs")
    ap.add_argument("--sim", action="store_true", help="simulated car and camera")
    ap.add_argument("--frame", help="with --sim or --look: an image file in place of the camera")
    ap.add_argument("--objects", help='with --sim: skip the detector, "name:x,y,radius;..." in pixels')
    ap.add_argument("--start", help="simulated start pose x,y,degrees")
    ap.add_argument("--out", help="folder for the log (default data/command/<date>_<time>)")
    ap.add_argument("--min-battery", type=int, default=15)
    ap.add_argument("--minutes", type=float, default=10, help="session time cap")
    args = ap.parse_args()
    import cv2

    order = language.split(args.text) if args.rules else language.Parser(args.model)(args.text)
    print(f"understood: {' -> '.join(order) if order else 'nothing to visit'}")
    if not order:
        return
    arena = Arena.load()
    if not args.sim and autocal.STATE.exists():
        r = json.loads(autocal.STATE.read_text())["radii_px"]
        arena.radii.update({-1: r["left"], 1: r["right"]})
    out = Path(args.out or Path(__file__).parent / "data" / "command" / time.strftime("%Y-%m-%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    finder = None if args.objects else language.Finder()

    def look_at(frame, car=None, car_len=75.0):
        found = finder.find(frame, order, car=car, car_len=car_len, threshold=args.threshold)
        cv2.imwrite(str(out / "command.jpg"), arena.draw(language.draw(frame, found, order)))
        return found

    if args.sim or args.look:
        if args.objects:
            found = parse_objects(args.objects)
        elif args.frame:
            found = look_at(cv2.imread(args.frame))
        else:
            from mustang.camera import Camera
            from mustang.vision import Colors
            cam = Camera(Colors.load().camera)
            cam.settle()
            found = look_at(cam.read()[0])
            cam.close()
        for name in dict.fromkeys(order):
            print(f"  {name}: " + ("at ({:.0f}, {:.0f}), radius {:.0f} px, score {:.2f}".format(*found[name])
                                    if name in found else "not found"))
        if not args.objects:
            print(f"wrote {out / 'command.jpg'}")
        if args.sim:
            start = tuple(float(v) for v in args.start.split(",")) if args.start else None
            r = simulate(order, found, start, arena, out)
            print(f"simulated {r['seconds']:.0f} s; closest to an object or the edge: {r['min_room']:.0f} px")
        return

    def look(s):
        pose, _ = s.fresh_pose()
        return look_at(s.v.frame, None if pose is None else (pose.x, pose.y), s.v.colors.car_len)

    run = SimpleNamespace(plan=[visit(order, look, out)], repeats=1, min_battery=args.min_battery,
                          minutes=args.minutes, motor_minutes=args.minutes)
    asyncio.run(autocal.real(run, arena, out))


if __name__ == "__main__":
    main()
