"""BLE driver for the car: connect, then keep resending the latest command at 25 Hz."""
import asyncio

from bleak import BleakClient

from .protocol import LIGHT, NEUTRAL, PERIOD, WRITE, find_car, packet


class Car:
    """Usage:

        async with Car() as car:
            car.set(steer=-1, throttle=0.3)
    """

    def __init__(self, address=None, max_throttle=0x50):
        self.address = address
        self.max_throttle = max_throttle  # offset from neutral at throttle = 1.0
        self.steer, self.throttle, self.lights = 0, 0.0, False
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
        return packet(
            steer=NEUTRAL + 0x7F * self.steer,
            throttle=NEUTRAL + round(self.max_throttle * self.throttle),
            flags=LIGHT if self.lights else 0,
        )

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
