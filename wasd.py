"""Drive the Maisto Mustang from the keyboard.

    W / S  or  Up / Down      forward / reverse (hold)
    A / D  or  Left / Right   steer left / right (hold)
    Shift      hold with a steer key for a gentler (pulsed) turn
    1 2 3      speed: slow / medium / full
    L          toggle headlights
    Q or Esc   quit

Run:  python wasd.py [BLE address]
Keys are read system-wide while this runs, so they work even if the
terminal loses focus. Quit before typing elsewhere.
"""
import asyncio
import sys

from bleak import BleakClient

from mustang.keys import down
from mustang.protocol import LIGHT, NEUTRAL, PERIOD, WRITE, find_car, packet

SPEEDS = {"1": 0x28, "2": 0x50, "3": 0x7F}  # offset from neutral
STEER = 0x7F
LEFT_IS_LOW = True  # flip if A and D come out swapped
PULSE_TICKS = 4  # pulse cycle length in 40 ms ticks
PULSE_ON = 2     # ticks per cycle with steering applied (2 of 4 = half-strength turn)


async def main():
    address = sys.argv[1] if len(sys.argv) > 1 else await find_car()
    if not address:
        sys.exit("Car not found. Is it switched on, with the phone app closed?")
    print(f"Connecting to {address}...")
    async with BleakClient(address) as client:
        print(__doc__.split("Run:")[0])
        speed, lights, l_was_down, tick = SPEEDS["1"], False, False, 0
        try:
            while client.is_connected and not down("q", "esc"):
                for key, value in SPEEDS.items():
                    if down(key):
                        speed = value
                l_down = down("l")
                if l_down and not l_was_down:
                    lights = not lights
                l_was_down = l_down

                throttle = NEUTRAL + speed * (down("w", "up") - down("s", "down"))
                turn = down("d", "right") - down("a", "left")
                # Steering hardware is left/centre/right only. Holding Shift pulses
                # full lock on and off to approximate a gentler turn.
                tick += 1
                if down("shift") and tick % PULSE_TICKS >= PULSE_ON:
                    turn = 0
                steer = NEUTRAL + STEER * turn * (1 if LEFT_IS_LOW else -1)

                data = packet(steer=steer, throttle=throttle, flags=LIGHT if lights else 0)
                await client.write_gatt_char(WRITE, data, response=False)
                print(f"\rthrottle={throttle:3d} steer={steer:3d} lights={'on ' if lights else 'off'}", end="")
                await asyncio.sleep(PERIOD)
        finally:
            if client.is_connected:
                for _ in range(5):
                    await client.write_gatt_char(WRITE, packet(), response=False)
                    await asyncio.sleep(PERIOD)
    print("\nStopped.")


if __name__ == "__main__":
    asyncio.run(main())
