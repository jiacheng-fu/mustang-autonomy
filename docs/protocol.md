# BLE protocol of the Maisto Tech 1:41 Mini Metal car

The car ships with no remote and no documentation; it is driven from a phone
app over Bluetooth Low Energy. This is what the app sends, worked out by
static analysis of the Android app and then verified by driving the car from a
PC with [bleak](https://github.com/hbldh/bleak).

## How it was recovered

1. A BLE scan with the car off and then on identified the device (it
   advertises a name beginning `Maisto`).
2. The Android app was decompiled with jadx. Searching the code for 128-bit
   UUIDs located the GATT service and the write and notify characteristics.
3. The class that builds the control packet gave the byte layout, the checksum
   and the 40 ms resend period.
4. Each finding was checked against the car: connect, toggle the headlights
   (the car's status frame confirms the flag), then drive.

No pairing, bonding or encryption is involved.

## GATT layout

| UUID (16-bit part) | Properties | Use |
|---|---|---|
| `ae30` | service | control service |
| `ae03` | write without response | control packets |
| `ae05` | indicate | status frames |
| `ae01`, `ae02`, `ae04`, `ae10` | various | present, not needed for driving |

All are in the standard base UUID `0000xxxx-0000-1000-8000-00805f9b34fb`.

## Control packet

Eight bytes, written to `ae03` every 40 ms (25 Hz):

| Byte | Value | Meaning |
|---|---|---|
| 0 | `66` | header |
| 1 | `00`–`FF` | steering, `80` neutral |
| 2 | `80` | unused channel |
| 3 | `00`–`FF` | throttle, `80` neutral, above `80` is forward |
| 4 | `80` | unused channel |
| 5 | flags | `40` = headlights on |
| 6 | checksum | XOR of bytes 1 to 5 |
| 7 | `99` | trailer |

Examples: neutral is `66 80 80 80 80 00 00 99`; headlights on is
`66 80 80 80 80 40 40 99`.

The app contains 13- and 16-byte variants of the same packet for other
products. This car accepts the 8-byte form.

## Status frame

The car answers each control packet on `ae05`, for example
`5a 3c 00 40 00 a5 00 00`:

| Byte | Meaning |
|---|---|
| 0 | `5a` header |
| 1 | battery percentage (`3c` = 60%) |
| 3 | flags echo (`40` = headlights on) |

The remaining bytes have not been decoded.

## Hardware findings

- **Steering has three positions.** The steering byte is accepted across its
  full range, but the wheels only go to full left, centre or full right. A
  sweep of five increasing values produced the same full-lock angle each time.
  Any controller for this car has to work with a discrete steering action.
- **Throttle is proportional.**
- **Commands persist.** The car keeps acting on the last packet, so a
  controller must send an explicit neutral packet when it stops.
