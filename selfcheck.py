"""Check that this machine can run the whole pipeline, with no car and no camera.

    python selfcheck.py

Draws a circular tape track and a car, then runs the real code on it: detection
and the line follower in a loop, a recording, training the network on that
recording, and the trained network driving. Takes about a minute. If this
passes, problems that show up later are about the hardware or the room, not
the software install.

The drawn car's speed, turning and delay are guesses, so the numbers here say
nothing about how the real car will do.
"""
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "tests"))

import cv2
import numpy as np
import torch

from mustang.controllers import LineFollower, NeuralPolicy
from virtual_track import drive


def main():
    gpu = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "none"
    print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
          f"torch {torch.__version__} (GPU: {gpu}), OpenCV {cv2.__version__}, numpy {np.__version__}")
    ok = True

    def report(name, passed, detail):
        nonlocal ok
        ok &= bool(passed)
        print(f"[{'ok' if passed else 'FAIL'}] {name}: {detail}")

    t = time.perf_counter()
    for direction, label in ((1, "clockwise"), (-1, "anticlockwise")):
        errors, laps = drive(LineFollower(), direction, ticks=300, start_offset=30)
        report(f"line follower, {label}", laps > 0.6 and np.abs(errors[100:]).max() < 25,
               f"{laps:.2f} laps, worst distance from the tape {np.abs(errors[100:]).max():.0f} px")
    per_frame = (time.perf_counter() - t) / 600
    # Informational: it includes drawing the test image, and shared CI machines are slow.
    print(f"[{'ok' if per_frame < 0.033 else 'slow'}] speed: {per_frame * 1000:.0f} ms per frame including drawing "
          "(the camera gives one every 33 ms)")

    with tempfile.TemporaryDirectory() as tmp:
        for direction, name in ((1, "cw"), (-1, "ccw")):
            rec = []
            for offset in (0, 30, -30):
                drive(LineFollower(), direction, ticks=300, start_offset=offset, record=rec)
            (Path(tmp) / name).mkdir()
            np.savez_compressed(Path(tmp) / name / "log.npz", views=np.array([v for v, _ in rec]),
                                actions=np.array([a for _, a in rec]), poses=np.zeros((len(rec), 4)))
        weights = str(Path(tmp) / "net.pt")
        r = subprocess.run([sys.executable, "train_bc.py", str(Path(tmp) / "cw"), str(Path(tmp) / "ccw"),
                            "--out", weights, "--epochs", "15"],
                           cwd=Path(__file__).parent, capture_output=True, text=True)
        lines = r.stdout.strip().splitlines()
        report("training", r.returncode == 0, f"{lines[0]}; {lines[-2]}" if r.returncode == 0 and len(lines) > 2 else r.stderr[-400:])
        if r.returncode == 0:
            for direction, label in ((1, "clockwise"), (-1, "anticlockwise")):
                errors, laps = drive(NeuralPolicy(weights), direction, ticks=300, start_offset=20)
                report(f"trained network, {label}", laps > 0.6 and np.abs(errors[100:]).max() < 30,
                       f"{laps:.2f} laps, worst distance from the tape {np.abs(errors[100:]).max():.0f} px")

    print("All good." if ok else "Something failed; fix this before using the car.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
