"""Connect to the Maisto Tech BLE car, list what it exposes, and optionally nudge it.

Protocol recovered from the Maisto TECH Android app (com.rxdrone.bletechcar):
    service        0000ae30-...
    write (drive)  0000ae03-...   control packet, resent every 40 ms
    notify         0000ae05-...   status frame: 5a, battery %, 00, flags, ...

Control packet (8-byte form):
    66  steer  ch2  throttle  ch4  flags  xor  99
    steer/throttle: 0x80 is neutral, 0x00..0xFF range, throttle > 0x80 is forward
    flags: 0x40 turns the headlights on
    xor = steer ^ ch2 ^ throttle ^ ch4 ^ flags
The app also has 13- and 16-byte forms; this car accepts the 8-byte one.

Usage:
    python car_probe.py                      # scan, connect, list services, read status
    python car_probe.py --address XX:XX:..   # skip the scan
    python car_probe.py --test lights        # blink headlights (car does not move)
    python car_probe.py --test drive         # creep forward ~0.5 s, then stop
"""
import argparse
import asyncio

from bleak import BleakClient, BleakScanner

from mustang.protocol import LIGHT, NOTIFY, PERIOD, SERVICE, WRITE, find_car, packet, parse_status


async def send_for(client, seconds, **kw):
    data = packet(**kw)
    for _ in range(int(seconds / PERIOD)):
        await client.write_gatt_char(WRITE, data, response=False)
        await asyncio.sleep(PERIOD)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--address")
    ap.add_argument("--test", choices=["lights", "drive"])
    args = ap.parse_args()

    address = args.address or await find_car()
    if not address:
        return

    async with BleakClient(address) as client:
        print(f"Connected to {address}\n")
        for service in client.services:
            print(f"service {service.uuid}")
            for ch in service.characteristics:
                print(f"    {ch.uuid}  {','.join(ch.properties)}")

        def on_notify(_, data):
            print(f"notify: {data.hex()}  {parse_status(data) or ''}")

        try:
            await client.start_notify(NOTIFY, on_notify)
        except Exception as e:
            print(f"Could not subscribe to {NOTIFY}: {e}")

        # Neutral packets: harmless, and the car may only report status while being driven.
        await send_for(client, 1.0)

        if args.test == "lights":
            for _ in range(3):
                await send_for(client, 0.5, flags=LIGHT)
                await send_for(client, 0.5)
        elif args.test == "drive":
            print("Creeping forward...")
            await send_for(client, 0.5, throttle=0xA0)
            await send_for(client, 0.5)
        print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
