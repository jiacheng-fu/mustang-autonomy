"""BLE driver for the car: connect, then keep resending the latest command at 25 Hz."""
import asyncio
import time

from bleak import BleakClient

from .protocol import LIGHT, NEUTRAL, PERIOD, WRITE, find_car, packet


# The car is weak. From rest it needs more throttle than it takes to keep going: more with the
# wheels turned, and more again in reverse. So every start from rest gets a brief kick of extra
# throttle with the wheels straight, and a harder one if the camera says it has not moved.
KICK, KICK_REV, KICK_S = 0x10, 0x18, 0.25  # extra throttle offset at a start, forward / reverse
KICK_STEP, KICK_RETRIES = 0x08, 2          # each retry kicks this much harder, at most this often
STRAIGHT_S = 0.5                           # wheels straight at a start until moving, at most this long


class Car:
    """Usage:

        async with Car() as car:
            car.set(steer=-1, throttle=0.3)
    """

    def __init__(self, address=None, max_throttle=0x50, assist=True):
        self.address = address
        self.max_throttle = max_throttle  # offset from neutral at throttle = 1.0
        self.steer, self.throttle, self.lights = 0, 0.0, False
        self.assist = assist  # kick and straighten at starts from rest (see KICK)
        self.moving = None    # True / False when the camera can tell, else None
        self._start = None    # [time, direction, retries] of the current start
        self._client = None
        self._task = None

    def set(self, steer=0, throttle=0.0, lights=None):
        """steer: -1 left, 0 centre, +1 right (the hardware has no in-between).
        throttle: -1.0 full reverse .. 1.0 full forward."""
        self.steer = max(-1, min(1, int(steer)))
        self.throttle = max(-1.0, min(1.0, float(throttle)))
        if lights is not None:
            self.lights = lights

    def stop(self):
        self.set(0, 0.0)

    def _packet(self):
        steer, offset = self.steer, round(self.max_throttle * self.throttle)
        if self.assist:
            steer, offset = self._assisted(steer, offset, time.perf_counter())
        return packet(
            steer=NEUTRAL + 0x7F * steer,
            throttle=NEUTRAL + max(-0x7F, min(0x7F, offset)),
            flags=LIGHT if self.lights else 0,
        )

    def _assisted(self, steer, offset, now):
        """(steer, offset) actually sent: the command, plus the start kick."""
        d = (offset > 0) - (offset < 0)
        if d == 0:
            self._start = None
            return steer, offset
        if self._start is None or self._start[1] != d:
            self._start = [now, d, 0]
        elif self.moving is False and now - self._start[0] > 0.7 and self._start[2] < KICK_RETRIES:
            self._start = [now, d, self._start[2] + 1]  # kicked and still not moving: harder
        t = now - self._start[0]
        if t < STRAIGHT_S and self.moving is not True:
            steer = 0
        if t < KICK_S:
            offset += d * ((KICK if d > 0 else KICK_REV) + KICK_STEP * self._start[2])
        return steer, offset

    async def _send_loop(self):
        while True:
            await self._client.write_gatt_char(WRITE, self._packet(), response=False)
            await asyncio.sleep(PERIOD)

    async def __aenter__(self):
        self.address = self.address or await find_car()
        if not self.address:
            raise RuntimeError("Car not found. Is it switched on, with the phone app closed?")
        self._client = BleakClient(self.address)
        await self._client.connect()
        self._task = asyncio.create_task(self._send_loop())
        return self

    async def __aexit__(self, *exc):
        self._task.cancel()
        if self._client.is_connected:
            for _ in range(5):  # the car keeps its last command, so send an explicit stop
                await self._client.write_gatt_char(WRITE, packet(), response=False)
                await asyncio.sleep(PERIOD)
            await self._client.disconnect()
