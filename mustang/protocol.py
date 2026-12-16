"""BLE control protocol for the Maisto Tech 1:41 Mini Metal car.

Recovered by static analysis of the vendor Android app and verified against
the car. See docs/protocol.md.
"""
SERVICE = "0000ae30-0000-1000-8000-00805f9b34fb"
WRITE = "0000ae03-0000-1000-8000-00805f9b34fb"
NOTIFY = "0000ae05-0000-1000-8000-00805f9b34fb"

NEUTRAL = 0x80
LIGHT = 0x40
PERIOD = 0.04  # the vendor app resends the control packet every 40 ms


def packet(steer=NEUTRAL, throttle=NEUTRAL, flags=0):
    """Build the 8-byte control packet.

    steer, throttle: 0x00..0xFF with 0x80 neutral; throttle > 0x80 is forward.
    flags: LIGHT turns the headlights on.
    """
    ch2 = ch4 = NEUTRAL
    for value in (steer, throttle, flags):
        if not 0 <= value <= 0xFF:
            raise ValueError(f"byte out of range: {value}")
    checksum = steer ^ ch2 ^ throttle ^ ch4 ^ flags
    return bytes([0x66, steer, ch2, throttle, ch4, flags, checksum, 0x99])


def parse_status(data):
    """Decode a status frame from the car, or return None if unrecognised."""
    if len(data) >= 4 and data[0] == 0x5A:
        return {"battery": data[1], "lights": bool(data[3] & LIGHT)}
    return None


async def find_car(timeout=10.0):
    """Scan for the car and return its BLE address, or None."""
    from bleak import BleakScanner

    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    for address, (device, adv) in found.items():
        name = adv.local_name or device.name or ""
        if SERVICE in adv.service_uuids or name.startswith("Maisto"):
            return address
    return None
