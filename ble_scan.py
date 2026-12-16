"""Scan for nearby BLE devices and save the result.

Usage:
    python ble_scan.py baseline   # run with the car OFF
    python ble_scan.py car        # run with the car ON (phone app closed)

The second run prints the devices that were not in the baseline.
"""
import asyncio
import json
import sys
from pathlib import Path

from bleak import BleakScanner

SCAN_SECONDS = 12
HERE = Path(__file__).parent


async def scan():
    found = await BleakScanner.discover(timeout=SCAN_SECONDS, return_adv=True)
    devices = {}
    for address, (device, adv) in found.items():
        devices[address] = {
            "name": adv.local_name or device.name,
            "rssi": adv.rssi,
            "service_uuids": list(adv.service_uuids),
            "manufacturer_data": {str(k): v.hex() for k, v in adv.manufacturer_data.items()},
            "service_data": {k: v.hex() for k, v in adv.service_data.items()},
        }
    return devices


def show(devices):
    for address, d in sorted(devices.items(), key=lambda kv: -kv[1]["rssi"]):
        print(f"{address}  rssi={d['rssi']:>4}  name={d['name']!r}")
        if d["service_uuids"]:
            print(f"    services: {d['service_uuids']}")
        if d["manufacturer_data"]:
            print(f"    manufacturer: {d['manufacturer_data']}")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "scan"
    devices = asyncio.run(scan())
    (HERE / f"scan_{label}.json").write_text(json.dumps(devices, indent=2))
    print(f"{len(devices)} devices seen in {SCAN_SECONDS}s\n")

    baseline_file = HERE / "scan_baseline.json"
    if label != "baseline" and baseline_file.exists():
        baseline = json.loads(baseline_file.read_text())
        baseline_names = {d["name"] for d in baseline.values() if d["name"]}
        new = {
            a: d
            for a, d in devices.items()
            if a not in baseline and not (d["name"] and d["name"] in baseline_names)
        }
        print(f"--- {len(new)} devices NOT in the baseline (car candidates) ---")
        show(new)
        print("\n--- everything seen ---")
    show(devices)


if __name__ == "__main__":
    main()
