"""Calibration without anyone placing or catching the car: the camera closes the loop.

    python autocal.py --show                     # draw the allowed area on a camera frame first
    python autocal.py --sim                      # dry run: simulated car and camera, no hardware
    python autocal.py                            # circles, straight runs, step turn, pulsed steering
    python autocal.py --plan circles --repeats 3

It runs the moves of calibrate.py, but before each one it drives the car to a
spot where the move fits, backing up and turning in several goes where room is
tight. Each move is saved the way calibrate.py saves it, so
`calibrate.py --analyze <out>` reads the folder; every tick driven, getting
around and coasting included, also goes to <out>/drive/log.npz for fitting the
simulator. The
full-lock radius of each side is re-measured from the circles and used for the
rest of the session and the next one (data/calib/autocal_state.json).

The car's leading bumper stays inside the allowed area of arena.json (see
mustang/arena.py). Before every command it checks that if it stopped one tick
later, it could still coast to a halt inside, allowing for latency, coasting
and a few degrees of heading error. Nothing is sent while the car is not seen,
and a heading that disagrees with the way the car is moving stops it.

Esc, Ctrl+C, or creating <out>/STOP ends the session with the car stopped.
Watch the first session in a new room.
"""
import argparse
import asyncio
import json
import math
import random
import signal
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from mustang.arena import Arena, wrap
from mustang.calib import summarize
from mustang.car import KICK, KICK_RETRIES, KICK_REV, KICK_S, KICK_STEP, STRAIGHT_S
from mustang.protocol import NEUTRAL, NOTIFY, PERIOD, WRITE, packet, parse_status

CRUISE = 0x2A        # throttle offset for getting around; 0x28 is the slowest that reliably drives
MAX_OFFSET = 0x30    # nothing faster is sent, apart from the start kick
KICK_MAX = KICK_REV + KICK_STEP * KICK_RETRIES
LOOK_S = 0.6         # rough stopping time: latency plus coasting
SCALE = 0x50         # throttle fraction = offset / SCALE, as in drive.py and calibrate.py
REST = 0.6           # neutral logged before each move, for the delay measurement
BACKUP_KEEP = 110    # room left behind the car after backing up for a straight run
STOP_ALLOW = 120     # a move's path has to be clear this far beyond what it needs
PIVOT_LEG = 0.5      # turning on the spot: each leg at most this many turning radii (see orient)
STATE = Path(__file__).parent / "data" / "calib" / "autocal_state.json"
# True speed (px/s) after a kicked start from rest at CRUISE, by seconds since the start: the 95th
# percentile of 175 starts (night of 2026-12-22 and 2026-12-23). The measured speed lags behind it.
START_T = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4)
START_V = (31, 89, 157, 197, 212, 236, 253, 273, 298, 328, 361, 379, 416)


def start_speed(t):
    return float(np.interp(t, START_T, START_V))


def sign(a):
    return 1 if a > 0 else -1


def v_steady(offset):
    """Steady speed in px/s for a throttle offset. First measured at 13% battery: about 270 px/s
    at 0x28 and 300 at 0x2A, taking about 2 s to get there."""
    return 270.0 + (abs(offset) - 0x28) * 20.0


class WallClock:
    def __init__(self):
        self.t0 = time.perf_counter()

    def now(self):
        return time.perf_counter() - self.t0

    async def sleep(self, s):
        await asyncio.sleep(max(0.0, s))


class VirtualClock:
    """Simulated time: sleeping advances it at once, so a simulated session runs as fast as it computes."""
    t0 = 0.0

    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    async def sleep(self, s):
        self.t += max(1e-3, s)  # always some progress, so no loop can spin in place
        await asyncio.sleep(0)


class Log:
    def __init__(self, path, clock, echo=True):
        self.f, self.clock, self.echo = open(path, "a"), clock, echo

    def __call__(self, s):
        line = f"{time.strftime('%H:%M:%S')} {self.clock.now():8.1f}s  {s}"
        if self.echo:
            print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


class Move:
    """A scripted calibration move: command(tick) -> (steer, offset) for `seconds`.

    Its path from rest is worked out once in the car's own frame, so whether it fits from a
    pose is a rotation and a lookup. `need` is how many pixels of that path have to be clear
    for the move to be worth running. A straight run (`backup`) backs up first, so the room
    behind the car counts too."""

    def __init__(self, name, command, seconds, need, arena, backup=False):
        self.name, self.command, self.seconds, self.need, self.backup = name, command, seconds, need, backup
        self.arena = arena
        self.rebuild()

    def rebuild(self):
        """Work the path out again, after the turning radii change."""
        self.paths = []
        for scale in (1.0, 1.12):  # the radius as measured, and a wider one in case it is off
            x = y = h = v = s = 0.0
            pts = [(0.0, 0.0, 0.0, 0.0)]
            for k in range(int(self.seconds / PERIOD)):
                steer, off = self.command(k)
                v += (v_steady(off) - v) * min(1.0, PERIOD / 0.8)
                ds = v * PERIOD
                if steer:
                    h += steer * ds / (self.arena.radii[steer] * scale)
                x, y, s = x + ds * math.cos(h), y + ds * math.sin(h), s + ds
                pts.append((x, y, h, s))
            self.paths.append(np.array(pts)[::2])
        self.grid = None

    def clearance(self, x, y, heading):
        """Clear path length in pixels from each pose; arrays in, array out."""
        a = self.arena
        X, Y, Hd = (np.atleast_1d(np.asarray(v, float))[:, None] for v in (x, y, heading))
        if self.backup:
            return a.straight_clear(X, Y, Hd, 1) + np.maximum(0.0, a.straight_clear(X, Y, Hd, -1) - BACKUP_KEEP)
        out = None
        for dh in (-0.21, 0.0, 0.21):  # a parked car's heading can read about 12 degrees off
            c, sn = np.cos(Hd + dh), np.sin(Hd + dh)
            for path in self.paths:
                px, py, ph, s = (path[:, i][None, :] for i in range(4))
                gx, gy, gh = X + px * c - py * sn, Y + px * sn + py * c, Hd + dh + ph
                bad = a.room(gx + a.look * np.cos(gh), gy + a.look * np.sin(gh)) < 0
                first = np.where(bad.any(axis=1), bad.argmax(axis=1), bad.shape[1] - 1)
                out = s[0][first] if out is None else np.minimum(out, s[0][first])
        # Not from right against an edge: the first moments are the least predictable.
        start = a.room(X[:, 0] + a.look * np.cos(Hd[:, 0]), Y[:, 0] + a.look * np.sin(Hd[:, 0]))
        return np.where(start >= 60, out, 0.0)

    def ready(self, x, y, heading, margin=0.0):
        return float(self.clearance(x, y, heading)[0]) >= self.need + STOP_ALLOW + margin

    def build_grid(self):
        w, h = self.arena.size
        gx, gy = np.meshgrid(np.arange(40, w, 40.0), np.arange(40, h, 40.0))
        hs = np.radians(np.arange(0, 360, 10.0))
        iy, ix = np.nonzero(self.arena.room(gx, gy) >= 90)
        ok = np.zeros(gx.shape + (len(hs),), bool)
        pts = np.column_stack([gx[iy, ix], gy[iy, ix]])
        good = self.clearance(np.repeat(pts[:, 0], len(hs)), np.repeat(pts[:, 1], len(hs)), np.tile(hs, len(pts)))
        ok[iy, ix] = (good >= self.need + STOP_ALLOW + 60).reshape(len(pts), len(hs))  # margin for arriving off
        # Prefer starts whose neighbours (40 px, 10 degrees) work too, so arriving a little off still works.
        robust = ok & np.roll(ok, 1, axis=2) & np.roll(ok, -1, axis=2)
        robust[1:] &= ok[:-1]
        robust[:-1] &= ok[1:]
        robust[:, 1:] &= ok[:, :-1]
        robust[:, :-1] &= ok[:, 1:]
        use = robust if robust.any() else ok
        self.grid = (pts, hs, use[iy, ix], self.arena.room(pts[:, 0], pts[:, 1]))

    def pick(self, x, y, heading, not_here=False):
        """Cheapest start pose (x, y, heading) for this move from where the car is, or None.
        not_here: skip starts at the car's own spot (it was just tried)."""
        if self.grid is None:
            self.build_grid()
        pts, hs, ok, rooms = self.grid
        d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        arrive = np.where(d > 150, np.arctan2(pts[:, 1] - y, pts[:, 0] - x), heading)  # heading on arrival, roughly
        r = 0.5 * (self.arena.radii[-1] + self.arena.radii[1])
        cost = d[:, None] + r * np.abs(wrap(hs[None, :] - arrive[:, None])) \
            + 1.5 * np.maximum(0.0, 170 - rooms)[:, None]  # tight spots are slow to turn in
        cost[~ok] = np.inf
        if not_here:
            cost[(d[:, None] < 45) & (np.abs(wrap(hs[None, :] - heading)) < math.radians(20))] = np.inf
        i = np.unravel_index(np.argmin(cost), cost.shape)
        return None if not np.isfinite(cost[i]) else (float(pts[i[0], 0]), float(pts[i[0], 1]), float(hs[i[1]]))


def moves(arena):
    """calibrate.py's moves, at the throttles this car is driven at."""
    r = 0.5 * (arena.radii[-1] + arena.radii[1])
    out = {}
    for name, side in (("circle_left", -1), ("circle_right", 1)):
        out[name] = Move(name, lambda k, side=side: (side, CRUISE), 6.0, 2 * math.pi * r, arena)
    for off in (0x28, 0x2A, 0x2C, 0x2E, 0x30):
        name = f"straight_{off / SCALE:.2f}"
        out[name] = Move(name, lambda k, off=off: (0, off), 3.0, 500, arena, backup=True)
    for on in (1, 2, 3):  # full lock for `on` ticks of every 4
        out[f"pulse_{on * 25}"] = Move(f"pulse_{on * 25}", lambda k, on=on: (1 if k % 4 < on else 0, CRUISE),
                                       6.0, min(1.4 * r * 4 / on, 400), arena)
    # Straight for a second, then full right: how long the steering takes to bite.
    out["step_right"] = Move("step_right", lambda k: (1 if k >= 25 else 0, CRUISE), 3.0, 300, arena)
    return out


class Vision:
    """Camera and detection on a thread; always holds the newest pose. Saves a still every 10 s."""

    def __init__(self, clock, frames_dir, log):
        import cv2

        from mustang.camera import Camera
        from mustang.vision import Background, Colors, load_background, perceive
        self.cv2, self.perceive, self.clock, self.dir, self.log = cv2, perceive, clock, frames_dir, log
        self.colors = Colors.load()
        self.cam = Camera(self.colors.camera)
        waited = self.cam.settle()
        first = self.cam.read()[0]
        if first is None:
            raise SystemExit("the camera gives no frames")
        saved = load_background(frame=first)
        if saved is None:
            raise SystemExit("no empty-track frame: run capture.py background first")
        # Start from the live view everywhere but around the car, then keep it current.
        self.bg = Background(saved, self.colors, frame=first)
        self.brightness = float(cv2.cvtColor(first[::8, ::8], cv2.COLOR_BGR2GRAY).mean())
        self.unsettled_since = None
        log(f"camera settled after {waited:.1f} s, brightness {self.brightness:.0f}")
        self.lock = threading.Lock()
        self.pose, self.stamp, self.frames, self.seen = None, 0.0, 0, 0
        self.frame = first        # the newest camera frame, for anything that wants to look at the floor
        self.running, self.saved = True, 0.0
        frames_dir.mkdir(parents=True, exist_ok=True)
        self.index = open(frames_dir / "index.csv", "a")
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        cv2, last = self.cv2, 0.0
        while self.running:
            f, st = self.cam.read()
            if f is None or st == last:
                time.sleep(0.003)
                continue
            last = st
            self.frame = f
            try:
                p = self.perceive(f, self.colors, self.bg.image).pose
                self.bg.update(f, p)
            except Exception as e:  # a vision error must not stop the stops
                self.log(f"vision error: {e}")
                p = None
            # Most of the floor suddenly unlike the empty-track frame: a light went on or off.
            # Nothing seen counts until the background has caught up (about 8 s).
            if self.bg.changed > 0.2:
                if self.unsettled_since is None:
                    self.log(f"the view changed ({self.bg.changed:.0%} of the floor): waiting for it to settle")
                    self.unsettled_since = st
                p = None
            elif self.unsettled_since is not None:
                self.log(f"view settled after {st - self.unsettled_since:.1f} s")
                self.unsettled_since = None
            with self.lock:
                self.pose, self.stamp = p, st - self.clock.t0
                self.frames += 1
                self.seen += p is not None
            if self.frames % 30 == 0:
                self.brightness = float(cv2.cvtColor(f[::8, ::8], cv2.COLOR_BGR2GRAY).mean())
            if self.stamp - self.saved > 10.0:
                self.saved = self.stamp
                name = f"{self.saved:08.1f}.jpg"
                cv2.imwrite(str(self.dir / name), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.index.write(f"{name},{p.x:.1f},{p.y:.1f},{p.heading:.4f}\n" if p else f"{name},,,\n")
                self.index.flush()

    def read(self):
        with self.lock:
            return self.pose, self.stamp

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cam.close()


class Abort(Exception):
    pass


class Session:
    def __init__(self, client, vision, arena, clock, log, out, table, min_battery=15, minutes=60,
                 motor_minutes=20, esc=lambda: False):
        self.client, self.v, self.arena, self.clock, self.log, self.out = client, vision, arena, clock, log, out
        self.table, self.min_battery, self.esc = table, min_battery, esc
        self.session_cap, self.motor_cap = minutes * 60, motor_minutes * 60
        self.stopfile = out / "STOP"
        self.stop_requested = False
        self.motor_s, self.battery = 0.0, None
        self.good, self.good_stamp = None, -1.0  # last accepted pose
        self.track = []           # recent accepted poses: speed and direction of travel
        self.all_rows = []        # every logged tick, for fitting the simulator
        self.results = {}
        self.hold = 0             # steer to hold while coasting to a stop
        self.current = "start"
        self.throttle_since = -10.0
        self.sent_offset = 0      # throttle offset of the last packet
        self.lock_start = False   # the current run starts legs at full lock, not wheels straight
        self.straight_ok = True   # the last stop check found a wheels-straight break-away safe
        self.last_success = clock.now()

    def now(self):
        return self.clock.now()

    def on_status(self, _, data):
        s = parse_status(data)
        if s:
            self.battery = s["battery"]

    async def send(self, steer, offset):
        offset = int(max(-(MAX_OFFSET + KICK_MAX), min(MAX_OFFSET + KICK_MAX, offset)))
        steer = int(max(-1, min(1, steer)))
        self.sent_offset = offset
        await self.client.write_gatt_char(WRITE, packet(steer=NEUTRAL + 0x7F * steer, throttle=NEUTRAL + offset),
                                          response=False)

    async def stop(self, seconds=0.5, steer=0):
        """Throttle to neutral, holding a steer for the first half second so the car coasts on a
        known arc. The coasting is logged too, to measure stopping distances."""
        t0 = self.now()
        for k in range(int(seconds / PERIOD)):
            s = steer if k < 12 else 0
            await self.send(s, 0)
            pose, new = self.fresh_pose()
            if new and pose is not None:
                self.all_rows.append((self.good_stamp, pose.x, pose.y, pose.heading, s, 0.0, "coast"))
            await self.clock.sleep(t0 + (k + 1) * PERIOD - self.now())

    def stopping(self):
        return self.stop_requested or self.stopfile.exists() or self.esc()

    def check_session(self):
        if self.stopping():
            raise Abort("stop requested")
        if self.now() > self.session_cap:
            raise Abort("session time cap")
        if self.motor_s > self.motor_cap:
            raise Abort("motor time cap")
        if self.battery is not None and self.battery < self.min_battery:
            raise Abort(f"battery at {self.battery}%")
        since = self.v.unsettled_since
        if since is not None and time.perf_counter() - since > 30:
            raise Abort("the view changed and has not settled for 30 s")
        if self.now() - self.last_success > 600:
            raise Abort("nothing has worked for 10 minutes")

    def fresh_pose(self):
        """(pose, new): the newest pose if believable, else the last good one for 0.3 s, else None."""
        pose, stamp = self.v.read()
        if pose is None or stamp == self.good_stamp:
            return (self.good if self.good is not None and self.now() - self.good_stamp < 0.3 else None), False
        if self.good is not None and stamp - self.good_stamp < 0.25 and \
                (math.hypot(pose.x - self.good.x, pose.y - self.good.y) > 100 or
                 abs(wrap(pose.heading - self.good.heading)) > 1.0):
            return self.good, False  # a jump or a turn too big to drive: ignore it for a moment
        self.good, self.good_stamp = pose, stamp
        self.track = [(st, x, y) for st, x, y in self.track if stamp - st < 0.3] + [(stamp, pose.x, pose.y)]
        return pose, True

    def motion(self):
        """(speed px/s, direction of travel) over the last 0.3 s of accepted poses."""
        if len(self.track) < 2 or self.track[-1][0] - self.track[0][0] < 0.1:
            return 0.0, None
        (t0, x0, y0), (t1, x1, y1) = self.track[0], self.track[-1]
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0), math.atan2(y1 - y0, x1 - x0)

    def speed(self):
        return self.motion()[0]

    def stop_dist(self):
        return max(self.speed(), 120.0) * LOOK_S

    def stop_plan(self, pose, steer, offset, straight=False, ahead=None, lock_start=False):
        """The steer to hold while stopping, if the car could carry on with this command for one
        more tick and still stop inside; None if it could not (so stop now).

        The car keeps going about 0.24 s on the command (camera and radio latency plus a tick),
        then coasts about v^2/628 px (measured: 85 px from 231 px/s) on whichever lock keeps the
        bumper inside. Checked for the heading as seen and 8 degrees either side of it."""
        a, d = self.arena, sign(offset)
        v = max(self.speed(), 140.0)
        # About to start (or to change direction), the command would begin with a kick.
        since = 0.0 if sign(self.sent_offset) != d else self.now() - self.throttle_since
        if since < 1.0:
            # Speeding up after a kick, faster than the measured speed shows: allow for the speed it
            # can have reached by the time a stop lands.
            v = max(self.speed() + 60.0,
                    start_speed(since + 0.24) * max(1.0, v_steady(offset) / v_steady(CRUISE)))
        l1, l2 = 0.24 * v, (1.15 * v) ** 2 / 628.0 + 15
        steers = ahead or [steer]  # a scripted move knows the steers it is about to send
        def ends_of(path):
            out = []
            for dh in (0.0, -0.14, 0.14):
                x, y, h = pose.x, pose.y, pose.heading + dh
                for s in path:
                    if not a.feasible(x, y, h, s, d, l1 / len(path)):
                        return None
                    px, py, ph = a.arc(x, y, h, s, d, l1 / len(path), n=2)
                    x, y, h = px[-1], py[-1], ph[-1]
                out.append((x, y, h))
            return out
        ends = ends_of(steers)
        if ends is None:
            return None
        # run() breaks away with the wheels straight, where that path is safe too; otherwise
        # (pointing at an edge, say) it starts on the lock it was given.
        self.straight_ok = True
        if since < STRAIGHT_S and not lock_start and any(steers):
            breakaway = ends_of([0])
            self.straight_ok = breakaway is not None
            ends += breakaway or []
        for s in ((0,) if straight else dict.fromkeys((steer, 0, -1, 1))):
            if all(a.feasible(x, y, h, s, d, l2) for x, y, h in ends):
                return s
        return None

    def coast_pose(self, pose, d):
        """Where the car would come to rest if stopped now, holding the planned steer."""
        v = self.speed()
        px, py, ph = self.arena.arc(pose.x, pose.y, pose.heading, self.hold, d, 0.2 * v + v * v / 628.0, n=2)
        return px[-1], py[-1], ph[-1]

    async def settle(self, seconds=0.6):
        await self.stop(seconds, self.hold)
        for _ in range(20):
            pose, _ = self.fresh_pose()
            if pose is not None:
                return pose
            await self.clock.sleep(0.1)
        return None

    async def run(self, name, policy, max_s, rest=0.0, straight=False, ahead=None, lock_start=False):
        """Drive with policy(pose, t) -> (steer, offset), or None when done, until done or a stop.
        Returns (reason, rows); rows are (t, x, y, heading, steer, throttle fraction) per frame."""
        self.check_session()
        self.current = name
        rows, hist = [], []
        self.lock_start = lock_start
        start, lost_since, kick_until, prev_offset, rekick_at = self.now(), None, 0.0, 0, 0.0
        kicks, straight_until = 0, 0.0
        mismatch, reason, tick = 0, "time", 0
        self.hold = 0
        try:
            while True:
                now = self.now()
                t = now - start
                if t > rest + max_s:
                    break
                if self.stopping():
                    reason = "stop requested"
                    break
                pose, new = self.fresh_pose()
                if pose is None:
                    lost_since = lost_since or now
                    if now - lost_since > 2.0:
                        reason = "car not seen for 2 s"
                        break
                else:
                    lost_since = None
                if t < rest:
                    steer, offset = 0, 0
                else:
                    cmd = policy(pose, t - rest)
                    if cmd is None:
                        reason = "done"
                        break
                    steer, offset = cmd
                    offset = max(-MAX_OFFSET, min(MAX_OFFSET, offset))
                if pose is None:
                    steer, offset = self.hold, 0  # never drive blind
                elif offset:
                    hold = self.stop_plan(pose, steer, offset, straight,
                                          ahead(t - rest) if ahead is not None and t >= rest else None,
                                          lock_start)
                    if hold is None:
                        reason = "boundary"
                        d = sign(offset)
                        bump = self.arena.room(pose.x + d * self.arena.look * math.cos(pose.heading),
                                               pose.y + d * self.arena.look * math.sin(pose.heading))
                        self.log(f"    [{name}] boundary at ({pose.x:.0f}, {pose.y:.0f}, "
                                 f"{math.degrees(wrap(pose.heading)):.0f} deg), steer {steer:+d}, "
                                 f"{'forward' if d > 0 else 'reverse'}, {self.speed():.0f} px/s, "
                                 f"bumper {float(bump):.0f} px inside")
                        break
                    self.hold = hold
                elif self.speed() > 20:
                    steer = self.hold  # still coasting: stay on the arc that was checked
                v, travel = self.motion()
                # The heading has to agree with the way the car is going, or every check above is wrong.
                if offset and new and v > 60 and travel is not None and \
                        abs(wrap(travel - pose.heading - (0 if offset > 0 else math.pi))) > math.radians(100):
                    mismatch += 1
                    if mismatch >= 3:
                        reason = "heading disagrees with travel"
                        break
                elif new:
                    mismatch = 0
                if offset and not prev_offset:
                    kick_until, rekick_at, self.throttle_since = now + KICK_S, now + 0.7, now
                    kicks, straight_until = 0, now + STRAIGHT_S
                if offset and now > rekick_at and v < 25:  # not moving yet: kick again, harder
                    kicks = min(kicks + 1, KICK_RETRIES)
                    kick_until, rekick_at, self.throttle_since = now + KICK_S, now + 0.7, now
                    straight_until = now + STRAIGHT_S
                if offset and now < straight_until and v < 25 and not lock_start and self.straight_ok:
                    steer = 0  # break away with the wheels straight, then turn
                kick = (KICK if offset > 0 else KICK_REV) + KICK_STEP * kicks
                sent = offset + (kick if offset > 0 else -kick) * (offset != 0 and now < kick_until)
                # Stall: throttle on for 2 s and the car has not moved 8 px in the last 1.2 s.
                if offset and pose is not None and new:
                    hist.append((now, pose.x, pose.y))
                if not offset:
                    hist.clear()
                if hist and now - hist[0][0] > 2.0:
                    recent = [p for p in hist if now - p[0] <= 1.2]
                    if recent and math.hypot(recent[-1][1] - recent[0][1], recent[-1][2] - recent[0][2]) < 8:
                        reason = "stalled"
                        break
                await self.send(steer, sent)
                if offset:
                    self.motor_s += PERIOD
                prev_offset = offset
                if new:
                    row = (self.good_stamp - start, pose.x, pose.y, pose.heading, steer, sent / SCALE)
                    rows.append(row)
                    self.all_rows.append((self.good_stamp,) + row[1:] + (name,))
                elif pose is None:
                    rows.append((t, np.nan, np.nan, np.nan, steer, sent / SCALE))
                tick = max(tick + 1, int((self.now() - start) / PERIOD) + 1)
                await self.clock.sleep(start + tick * PERIOD - self.now())
        finally:
            await self.stop(0.5, self.hold)
            self.lock_start = False
        return reason, rows

    # ---- getting around ------------------------------------------------------------------------

    def _reversing(self, choose):
        """Wrap choose(pose, d, leg) -> (steer, offset), None (nothing safe this way) or 'done'.
        Goes forward while choose() offers something safe, otherwise stops and backs up, and so
        on; changes direction only from (near) standstill. Gives up after 14 changes."""
        st = {"d": 1, "switching": False, "flips": 0, "leg_from": None}

        def policy(pose, t):
            if pose is None:
                return 0, 0
            if st["switching"]:
                if self.speed() > 30:
                    return 0, 0
                st["switching"], st["d"], st["flips"] = False, -st["d"], st["flips"] + 1
                st["leg_from"] = (pose.x, pose.y)
                if st["flips"] > 14:
                    return None
            if st["leg_from"] is None:
                st["leg_from"] = (pose.x, pose.y)
            leg = math.hypot(pose.x - st["leg_from"][0], pose.y - st["leg_from"][1])
            cmd = choose(pose, st["d"], leg)
            if cmd == "done":
                return None
            if cmd is None:
                st["switching"] = True
                return 0, 0
            return cmd
        return policy, st

    def can_drive(self, pose, s, d, length, lock_start=False):
        """Whether a choose() may offer steer s in direction d: room for `length` px on that arc,
        and the run's own stop check (start kick included) would accept it. Offering what the
        check refuses stops the run at once, again and again, without the car moving."""
        return self.arena.feasible(pose.x, pose.y, pose.heading, s, d, length, margin=10) and \
            self.stop_plan(pose, s, d * CRUISE, lock_start=lock_start or self.lock_start) is not None

    def nav_choose(self, tx, ty, tol, goal_ok=None):
        a = self.arena

        def choose(pose, d, leg):
            v = self.speed()
            dist = math.hypot(tx - pose.x, ty - pose.y)
            if dist < max(tol, 0.8 * (0.15 * v + v * v / 630.0)) or \
                    (goal_ok is not None and goal_ok(*self.coast_pose(pose, d))):
                return "done"
            err = wrap(math.atan2(ty - pose.y, tx - pose.x) - pose.heading)
            S, side = self.stop_dist() + 30, sign(err)
            if d > 0:
                want = 0 if abs(err) < math.radians(8) else side
                r = a.radii[side]
                ox = pose.x + r * math.cos(pose.heading + side * math.pi / 2)
                oy = pose.y + r * math.sin(pose.heading + side * math.pi / 2)
                if want and math.hypot(tx - ox, ty - oy) < 0.9 * r:
                    want = 0  # target inside the turning circle: straight on to make room, or back up
                for s in dict.fromkeys((want, 0, side, -side)):
                    if s == -side and abs(err) > math.radians(30):
                        continue  # turning away from the target is no use
                    if self.can_drive(pose, s, 1, S):
                        return s, CRUISE
                return None
            # Backing up: swing the nose towards the target, until going forward is comfortable.
            if leg > 40 and (leg > 170 or abs(err) < math.radians(25) or
                             a.feasible(pose.x, pose.y, pose.heading, side, 1, S + 160, margin=10)):
                return None
            want = -side if abs(err) > math.radians(8) else 0
            for s in dict.fromkeys((want, 0, -want)):
                if self.can_drive(pose, s, -1, S):
                    return s, -CRUISE
            return None
        return choose

    def orient_choose(self, theta, tol, goal_ok=None, leg=1.0):
        """Turn towards heading theta: forward on one lock, back on the other, and so on, so the
        car turns more or less on the spot. Each leg is at most `leg` turning radii of travel
        (1.0: about 57 degrees a leg); shorter legs need less room and more direction changes."""
        a, rot = self.arena, {"sign": None}

        def choose(pose, d, travelled):
            err = wrap(theta - pose.heading)
            v = self.speed()
            coast = 0.15 * v + v * v / 630.0
            coast_turn = coast / a.radii[rot["sign"] or 1]
            turning_on = rot["sign"] is not None and self.hold == rot["sign"] * d  # the coast keeps turning
            if abs(err) < tol or (v > 40 and turning_on and abs(err) < tol + coast_turn and rot["sign"] == sign(err)):
                return "done"
            if goal_ok is not None and goal_ok(*self.coast_pose(pose, d)):
                return "done"
            if rot["sign"] is None or (rot["sign"] != sign(err) and abs(err) < math.radians(150)):
                rot["sign"] = sign(err)
            if travelled + coast > leg * a.radii[rot["sign"]]:
                return None  # far enough this way, coasting included: change direction
            s = rot["sign"] * d  # forward: steer towards; backing up: steer away
            if self.can_drive(pose, s, d, self.stop_dist() + 20):
                return s, d * CRUISE
            return None
        return choose

    async def go_to(self, tx, ty, tol=40, tries=3, goal_ok=None):
        for _ in range(tries):
            policy, st = self._reversing(self.nav_choose(tx, ty, tol, goal_ok))
            reason, _ = await self.run(f"nav to ({tx:.0f},{ty:.0f})", policy, 30)
            if reason == "done" and st["flips"] <= 14:
                return True
            self.log(f"  getting to ({tx:.0f}, {ty:.0f}) stopped: {reason}"
                     + (f" after {st['flips']} direction changes" if st["flips"] else ""))
            await self.recover(reason)
        return False

    async def orient(self, theta, tol=math.radians(10), tries=3, goal_ok=None, leg=PIVOT_LEG, lock_start=True):
        """Turn on the spot. Half-radius legs started on the lock: measured on the car (pivots
        step, 2026-12-23), a half turn kept both ends of the car within 100 to 125 px of where its
        centre started, in 6 to 7 s; legs of a whole radius started straight took 144 to 192 px,
        and a plain full-lock U-turn takes about 2R + half the car (some 280 px)."""
        for _ in range(tries):
            policy, st = self._reversing(self.orient_choose(theta, tol, goal_ok, leg=leg))
            reason, _ = await self.run(f"turn to {math.degrees(theta):.0f}", policy, 25, lock_start=lock_start)
            pose = await self.settle(0.3)
            if pose is not None and (abs(wrap(theta - pose.heading)) < 2 * tol or
                                     (goal_ok is not None and goal_ok(pose.x, pose.y, pose.heading))):
                return True
            if reason == "done" and st["flips"] <= 14:
                continue  # coasted past: try again from here
            self.log(f"  turning to {math.degrees(theta):.0f} deg stopped: {reason}")
            await self.recover(reason)
        return False

    async def pivot(self, delta, leg, lock_start=False):
        """Turn by `delta` radians on the spot with legs of `leg` turning radii, and measure the
        room it took: how far any end of the car got from where its centre started."""
        pose = await self.settle()
        if pose is None:
            return None
        x0, y0, h0, t0 = pose.x, pose.y, pose.heading, self.now()
        name = f"pivot {math.degrees(delta):+.0f} leg {leg:g}" + (" lock start" if lock_start else "")
        rows, flips, end, reason = [], 0, pose, "time"
        while self.now() - t0 < 40:  # like orient(): a coast past the target is tried again from there
            policy, st = self._reversing(self.orient_choose(h0 + delta, math.radians(10), leg=leg))
            reason, more = await self.run(name, policy, 40 - (self.now() - t0), lock_start=lock_start)
            rows += more
            flips += st["flips"]
            end = await self.settle(0.6)
            if end is None or abs(wrap(h0 + delta - end.heading)) < math.radians(20) or reason != "done":
                break
        st = {"flips": flips}
        a = np.array(rows, float).reshape(-1, 6)
        a = a[np.isfinite(a[:, 1])]
        half = 0.5 * self.v.colors.car_len
        if end is not None:
            a = np.vstack([a, [[self.now() - t0, end.x, end.y, end.heading, 0, 0]]])
        ends = [np.hypot(a[:, 1] + k * half * np.cos(a[:, 3]) - x0, a[:, 2] + k * half * np.sin(a[:, 3]) - y0)
                for k in (-1, 1)]
        miss = math.degrees(wrap(h0 + delta - end.heading)) if end is not None else float("nan")
        out = dict(leg=leg, lock_start=lock_start, target_deg=round(math.degrees(delta)), off_target_deg=round(miss),
                   seconds=round(self.now() - t0, 1), direction_changes=st["flips"], reason=reason,
                   centre_reach_px=round(float(np.hypot(a[:, 1] - x0, a[:, 2] - y0).max()), 1),
                   body_reach_px=round(float(np.max(ends)), 1),
                   radius_px=round(0.5 * (self.arena.radii[-1] + self.arena.radii[1]), 1))
        self.log(f"  {name}: ended {out['off_target_deg']} deg off target after {out['seconds']} s, "
                 f"{out['direction_changes']} direction changes, ends of the car within "
                 f"{out['body_reach_px']:.0f} px of the start ({reason})")
        self.results.setdefault(f"pivot_{leg:g}" + ("_lock" if lock_start else ""), []).append(out)
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1))
        self.last_success = self.now()
        return out

    async def recover(self, reason):
        if reason == "stalled":
            await self.unstick()
        elif reason.startswith("car not seen"):
            await self.wait_for_car()
        await self.clock.sleep(0.5)
        self.check_session()

    async def wait_for_car(self, seconds=60):
        """Never drive blind: wait for the car to be seen again."""
        t = self.now()
        while self.now() - t < seconds:
            if self.fresh_pose()[0] is not None:
                return True
            await self.clock.sleep(0.5)
            self.check_session()
        raise Abort(f"car not seen for {seconds} s")

    async def unstick(self):
        """After a stall: short tries with a little more throttle, each still bound by the checks."""
        for i, (steer, d) in enumerate(((0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))):
            before = self.fresh_pose()[0]
            if before is None or not self.arena.feasible(before.x, before.y, before.heading, steer, d, 80):
                continue
            reason, _ = await self.run(f"escape {i}", lambda p, t, steer=steer, d=d:
                                       None if t > 0.6 else (steer, d * (CRUISE + 6)), 1.2)
            after = self.fresh_pose()[0]
            moved = math.hypot(after.x - before.x, after.y - before.y) if after is not None else 0
            self.log(f"  escape {i} (steer {steer:+d}, {'forward' if d > 0 else 'reverse'}): "
                     f"{reason}, moved {moved:.0f} px")
            if moved > 20:
                return True
            await self.clock.sleep(0.4)
        return False

    # ---- calibration moves ---------------------------------------------------------------------

    async def prepare(self, move, tries=4):
        """Bring the car to a standstill somewhere this move fits, from wherever it is."""
        last = None
        for _ in range(tries):
            pose = await self.settle()
            if pose is None:
                await self.wait_for_car()
                continue
            if move.ready(pose.x, pose.y, pose.heading):
                return True
            cand = move.pick(pose.x, pose.y, pose.heading,
                             not_here=last is not None and math.hypot(last[0] - pose.x, last[1] - pose.y) < 45)
            last = (pose.x, pose.y)
            if cand is None:
                self.log(f"  nowhere for {move.name} to fit")
                return False
            x, y, th = cand
            self.log(f"  {move.name}: from ({pose.x:.0f}, {pose.y:.0f}, {math.degrees(wrap(pose.heading)):.0f} deg) "
                     f"to ({x:.0f}, {y:.0f}, {math.degrees(wrap(th)):.0f} deg)")

            def ok(px, py, ph):
                return move.ready(px, py, ph, margin=30)
            if math.hypot(x - pose.x, y - pose.y) > 45:
                await self.go_to(x, y, goal_ok=ok)
            await self.orient(th, goal_ok=ok)
        pose = await self.settle()
        return pose is not None and move.ready(pose.x, pose.y, pose.heading)

    async def back_up(self):
        """Reverse straight in short pulses until the room behind is used up. Short pulses keep
        the car slow, so it can stop close to the edge, leaving more room for the run ahead."""
        for _ in range(15):
            pose = await self.settle(0.3)
            if pose is None:
                return
            behind = float(self.arena.straight_clear(np.array([[pose.x]]), np.array([[pose.y]]),
                                                     np.array([[pose.heading]]), -1)[0])
            if behind < BACKUP_KEEP + 30:
                return
            reason, _ = await self.run("back up", lambda p, t: None if t > 0.5 else (0, -0x28), 1.0, straight=True)
            if reason not in ("boundary", "done", "time"):
                self.log(f"  backing up stopped: {reason}")
                return

    async def move(self, move):
        """One logged move, as calibrate.py runs it: REST s of neutral, then command(tick)."""
        if move.backup:
            await self.back_up()
            pose = await self.settle()
            if pose is None or move.clearance(pose.x, pose.y, pose.heading)[0] < move.need * 0.7:
                self.log(f"  {move.name}: not enough room after backing up, skipped")
                return None
        await self.clock.sleep(0.6)
        reason, rows = await self.run(move.name, lambda p, t: move.command(int(t / PERIOD)), move.seconds,
                                      rest=REST, straight=move.backup,
                                      ahead=lambda t: [move.command(int(t / PERIOD) + i)[0] for i in range(6)])
        a = np.array(rows, float).reshape(-1, 6)
        run = dict(t=a[:, 0], x=a[:, 1], y=a[:, 2], heading=a[:, 3], steer=a[:, 4], throttle=a[:, 5])
        k = 1
        while (self.out / f"{move.name}_{k}.npz").exists():
            k += 1
        path = self.out / f"{move.name}_{k}.npz"
        np.savez_compressed(path, **run)
        s = summarize(run, self.v.colors.px_per_m)
        s_px = summarize(run, None)
        driven = float(np.nansum(np.hypot(np.diff(a[:, 1]), np.diff(a[:, 2])))) if len(a) > 1 else 0.0
        self.log(f"  {path.stem}: stopped ({reason}), {len(rows)} frames, {driven:.0f} px driven; "
                 + ", ".join(f"{key} {val:.3g}" for key, val in s.items() if key != "unit") + f" [{s['unit']}]")
        entry = dict(file=path.name, reason=reason, driven_px=driven)
        entry.update({(f"{key}_px" if key in ("speed", "radius") else key): val
                      for key, val in s_px.items() if key != "unit"})
        self.results.setdefault(move.name, []).append(entry)
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1))
        self.last_success = self.now()
        # A circle of more than a lap gives the radius for its side: use it from now on.
        if move.name.startswith("circle_") and "radius" in s_px and s_px.get("detected", 0) > 0.9 and \
                driven > 1.2 * 2 * math.pi * s_px["radius"] and 70 < s_px["radius"] < 220:
            side = -1 if move.name == "circle_left" else 1
            old = self.arena.radii[side]
            self.arena.radii[side] = s_px["radius"] if len(self.results[move.name]) == 1 else \
                0.5 * (old + s_px["radius"])
            self.log(f"  full-lock radius {'left' if side < 0 else 'right'}: {self.arena.radii[side]:.0f} px "
                     f"(was {old:.0f}); planning with it from now on")
            for m in self.table.values():
                m.rebuild()
        return reason


async def do_step(s, step):
    if callable(step):  # a step from another script (command.py), given the session
        await step(s)
        return
    if step == "centre":
        s.log(f"step: to the roomiest spot {tuple(round(c) for c in s.arena.centre)}")
        if await s.go_to(*s.arena.centre):
            s.last_success = s.now()
        return
    if step == "explore":
        # Wander between random points for three minutes: varied driving for fitting the simulator.
        s.log("step: explore")
        t, (w, h) = s.now(), s.arena.size
        while s.now() - t < 180:
            x, y = random.uniform(0, w), random.uniform(0, h)
            if s.arena.room(x, y) >= 80 and await s.go_to(x, y, tol=50, tries=1):
                s.last_success = s.now()
        return
    if step == "pivots":
        # Turning round on the spot with shorter and shorter legs: the room each needs, and the time.
        s.log("step: pivots")
        for leg, lock in ((1.0, False), (0.5, False), (0.5, True), (0.25, True)):
            for delta in (math.radians(179), math.radians(-179)):
                pose = await s.settle()
                if pose is None or s.arena.room(pose.x, pose.y) < 200:
                    await s.go_to(*s.arena.centre, tol=40)
                await s.pivot(delta, leg, lock)
        return
    names = {"circles": ["circle_left", "circle_right"],
             "straight": [n for n in s.table if n.startswith("straight")],
             "pulses": ["pulse_25", "pulse_50", "pulse_75"],
             "step": ["step_right"]}.get(step)
    if names is None:
        s.log(f"unknown step {step}")
        return
    for name in names:
        ok = await s.prepare(s.table[name])
        s.log(f"step: {name}" + ("" if ok else " (could not get ready, skipped)"))
        if ok:
            await s.move(s.table[name])


async def session(s, plan, repeats):
    """Run the plan. Always ends with neutral sent."""
    try:
        for _ in range(repeats):
            for step in plan:
                await do_step(s, step)
    except Abort as e:
        s.log(f"session ended: {e}")
    except Exception:
        s.log("error:\n" + traceback.format_exc())
    finally:
        await s.stop(1.0)
    if s.all_rows:  # in a subfolder, so calibrate.py --analyze does not take it for a move
        a = np.array([r[:6] for r in s.all_rows], float)
        (s.out / "drive").mkdir(exist_ok=True)
        np.savez_compressed(s.out / "drive" / "log.npz", t=a[:, 0], x=a[:, 1], y=a[:, 2], heading=a[:, 3],
                            steer=a[:, 4], throttle=a[:, 5], phase=np.array([r[6] for r in s.all_rows]))


# ---- simulation ---------------------------------------------------------------------------------

class SimCar:
    """Answers commands roughly as the real car did: 0.12 s latency, about 2 s to reach speed,
    coasting at 314 px/s^2, a slightly different radius each side. From rest it needs more
    throttle than cruising takes: more with the wheels turned, more again in reverse."""

    def __init__(self, arena, x, y, heading):
        self.arena = arena
        self.x, self.y, self.h, self.v, self.t = x, y, heading, 0.0, 0.0
        self.cmds = [(-1.0, 0, 0)]
        self.states = {}           # camera frame index -> (x, y, heading)
        self.radius = {-1: 126.0, 1: 123.0}
        self.min_room = float(arena.room(x, y))

    def advance(self, t):
        while t - self.t > 1e-6:
            dt = min(1 / 120, t - self.t)
            due = [c for c in self.cmds if c[0] <= self.t - 0.12]
            _, steer, off = due[-1]
            if off == 0:
                self.v = math.copysign(max(0.0, abs(self.v) - 314.0 * dt), self.v)
            elif abs(self.v) < 5 and abs(off) < 0x2C + 0x08 * (steer != 0) + 0x0C * (off < 0):
                self.v = 0.0  # too weak to break away
            else:
                target = 0.0 if abs(off) < 0x20 else math.copysign(v_steady(off), off)
                self.v += (target - self.v) * min(1.0, dt / 0.8)
            if steer:
                self.h += self.v / self.radius[steer] * steer * dt
            self.x += self.v * math.cos(self.h) * dt
            self.y += self.v * math.sin(self.h) * dt
            self.t += dt
            self.min_room = min(self.min_room, float(self.arena.room(self.x, self.y)))
            self.states.setdefault(int(self.t * 30), (self.x, self.y, self.h))
        self.cmds = self.cmds[-60:]
        for k in [k for k in self.states if k < int(self.t * 30) - 10]:
            del self.states[k]


class SimClient:
    def __init__(self, car, clock):
        self.car, self.clock = car, clock

    async def write_gatt_char(self, uuid, data, response=False):
        steer = {0x01: -1, NEUTRAL: 0, 0xFF: 1}[data[1]]
        self.car.cmds.append((self.clock.now(), steer, data[3] - NEUTRAL))


class SimVision:
    """30 fps camera, two frames of latency, 3% missed frames, the odd backwards heading and a
    slowly wandering heading error of up to 10 degrees."""

    def __init__(self, car, clock, px_per_m=650.0):
        self.car, self.clock = car, clock
        self.colors = SimpleNamespace(px_per_m=px_per_m, car_len=75.0)
        self.brightness, self.unsettled_since = 16.0, None
        self.frames = self.seen = 0
        self._last = -1

    def read(self):
        self.car.advance(self.clock.now())
        k = int(self.clock.now() * 30)
        state = self.car.states.get(k - 2)
        rng = np.random.default_rng(k)
        seen = state is not None and rng.random() > 0.03
        if k != self._last:
            self._last, self.frames, self.seen = k, self.frames + 1, self.seen + seen
        if not seen:
            return None, k / 30
        x, y, h = state
        h += math.pi * (rng.random() < 0.004) + math.radians(10) * math.sin(k / 210)
        return SimpleNamespace(x=x + rng.normal(0, 1), y=y + rng.normal(0, 1),
                               heading=h + rng.normal(0, 0.03)), k / 30

    def close(self):
        pass


def simulate(plan, start=None, repeats=1, arena=None, out=None, echo=True):
    """A whole session against SimCar, in simulated time. Returns a summary dict."""
    arena = arena or Arena.load()
    out = Path(out or tempfile.mkdtemp(prefix="autocal_sim_"))
    out.mkdir(parents=True, exist_ok=True)
    x, y, deg = start or (*arena.centre, 0.0)
    clock = VirtualClock()
    car = SimCar(arena, x, y, math.radians(deg))
    log = Log(out / "session.log", clock, echo)
    s = Session(SimClient(car, clock), SimVision(car, clock), arena, clock, log, out, moves(arena))
    asyncio.run(session(s, plan, repeats))
    done = sum(len(v) for v in s.results.values())
    log(f"simulated: {done} moves, closest the car's centre came to the edge {car.min_room:.0f} px, "
        f"radii {arena.radii[-1]:.0f}/{arena.radii[1]:.0f} px, {clock.now():.0f} s simulated")
    return dict(moves=done, results=s.results, min_room=car.min_room, radii=dict(arena.radii), out=out)


# ---- the real thing -----------------------------------------------------------------------------

async def real(args, arena, out):
    from bleak import BleakClient

    from mustang.protocol import find_car
    try:
        from mustang.keys import down
        esc = lambda: down("esc")  # noqa: E731
    except Exception:
        esc = lambda: False  # noqa: E731
    clock = WallClock()
    log = Log(out / "session.log", clock)
    vision = Vision(clock, out / "frames", log)
    try:
        t = time.time()
        while vision.read()[1] == 0.0 and time.time() - t < 10:
            await asyncio.sleep(0.1)
        await asyncio.sleep(1.0)
        # The car has to be seen in one place in most frames for 1.5 s before anything is sent.
        samples = []
        for _ in range(30):
            samples.append(vision.read()[0])
            await asyncio.sleep(0.05)
        found = [p for p in samples if p is not None]
        pose = None
        if len(found) >= 0.7 * len(samples):
            mx, my = np.median([p.x for p in found]), np.median([p.y for p in found])
            near = [p for p in found if math.hypot(p.x - mx, p.y - my) < 30]
            if len(near) >= 0.7 * len(samples):
                pose = near[-1]
        log(f"start: plan {','.join(getattr(p, '__name__', p) for p in args.plan)} x{args.repeats}; car "
            + (f"at ({pose.x:.0f}, {pose.y:.0f})" if pose else "NOT found") + f", seen in {len(found)} of "
            f"{len(samples)} checks; brightness {vision.brightness:.0f}; "
            f"radii {arena.radii[-1]:.0f}/{arena.radii[1]:.0f} px")
        if pose is None:
            raise SystemExit("the car is not steadily in view: not driving")
        if arena.room(pose.x, pose.y) < -20:
            log("the car is outside the allowed area; it will only make moves that bring it back")
        address = await find_car()
        if not address:
            raise SystemExit("car not found over Bluetooth")
        async with BleakClient(address) as client:
            s = Session(client, vision, arena, clock, log, out, moves(arena), args.min_battery, args.minutes,
                        args.motor_minutes, esc)
            signal.signal(signal.SIGINT, lambda *_: setattr(s, "stop_requested", True))
            try:
                await client.start_notify(NOTIFY, s.on_status)
            except Exception as e:
                log(f"no status notifications: {e}")
            await s.stop(1.0)
            log(f"connected; battery {s.battery}%")
            await session(s, args.plan, args.repeats)
            STATE.parent.mkdir(parents=True, exist_ok=True)
            STATE.write_text(json.dumps({"radii_px": {"left": arena.radii[-1], "right": arena.radii[1]},
                                         "from": out.name}, indent=1))
            log(f"done: motor on {s.motor_s:.0f} s, battery {s.battery}%, "
                f"camera saw the car in {vision.seen} of {vision.frames} frames")
    finally:
        vision.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", default="circles,straight,step,pulses",
                    help="comma list of: circles, straight, step, pulses, pivots, centre, explore")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", help="folder for the runs (default data/calib/auto_<date>_<time>)")
    ap.add_argument("--min-battery", type=int, default=15, help="stop below this battery percentage")
    ap.add_argument("--minutes", type=float, default=60, help="session time cap")
    ap.add_argument("--motor-minutes", type=float, default=20, help="cap on time with the motor on")
    ap.add_argument("--sim", action="store_true", help="simulated car and camera, no hardware")
    ap.add_argument("--start", help="simulated start pose x,y,degrees (default: the roomiest spot)")
    ap.add_argument("--show", action="store_true", help="draw the allowed area on a camera frame and exit")
    args = ap.parse_args()
    args.plan = args.plan.split(",")
    arena = Arena.load()
    if not args.sim and STATE.exists():
        r = json.loads(STATE.read_text())["radii_px"]
        arena.radii.update({-1: r["left"], 1: r["right"]})
    if args.show:
        import cv2

        from mustang.camera import Camera
        from mustang.vision import Colors
        cam = Camera(Colors.load().camera)
        time.sleep(3.0)
        frame, _ = cam.read()
        cam.close()
        path = Path(__file__).parent / "data" / "frames" / "arena.jpg"
        cv2.imwrite(str(path), arena.draw(frame, gain=255.0 / max(frame.mean(), 1.0) * 0.4))
        print(f"wrote {path}: green is the allowed area, yellow the roomiest spot")
        return
    if args.sim:
        start = tuple(float(v) for v in args.start.split(",")) if args.start else None
        simulate(args.plan, start, args.repeats, arena, args.out)
        return
    out = Path(args.out or Path(__file__).parent / "data" / "calib" / time.strftime("auto_%Y-%m-%d_%H%M"))
    out.mkdir(parents=True, exist_ok=True)
    asyncio.run(real(args, arena, out))


if __name__ == "__main__":
    main()
