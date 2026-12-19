# mustang-autonomy

Off-board self-driving for a stock Bluetooth toy car. The car is a Maisto Tech
1:41 Ford Mustang: no sensors, no onboard compute, no SDK, and normally driven
from a phone app. Here a PC does everything. An overhead webcam watches the
floor, software finds the car and the track, a controller (classical or a
neural network) picks steering and throttle, and commands go to the car over a
Bluetooth Low Energy protocol recovered by reverse-engineering the vendor app.
The car is unmodified apart from two stickers on its roof.

```
webcam ──> perception ──────────> controller ──────────> BLE driver ──> car
720p30     tape mask, car pose,   teleop | line follower   25 Hz, 8-byte
           car's-eye view         | neural network         packets
                │                       ▲
                └──> demonstrations ──> behaviour cloning
```

## Status

This is a work in progress. What is and is not done:

| Part | State |
|---|---|
| BLE protocol reverse-engineered ([write-up](docs/protocol.md)) | Done, verified on the car |
| Keyboard driving from the PC (`wasd.py`) | Done, verified on the car |
| Perception: tape track, car pose from roof stickers, car's-eye view | Implemented; tested on synthetic frames, not yet on the real camera |
| Line-following controller | Implemented; unit-tested, not yet run on the car |
| Calibration moves (speed, delay, turning radius) | Implemented; unit-tested on synthetic tracks, not yet run on the car |
| Demonstration recording and CNN behaviour cloning | Implemented; no real data collected yet |
| Simulator and sampling-based MPC planner | Working in simulation |
| MLP policy distilled from the planner (DAgger) | Training script written; results pending |
| Open-vocabulary object detection, language commands | Planned |

## The interesting constraints

- **Three-position steering.** The wheels go full left, centre or full right
  and nothing in between, whatever value is sent. Every controller here
  outputs a discrete steering action, and the planner samples over discrete
  action sequences instead of perturbing a continuous one.
- **Latency.** Camera and Bluetooth delay means the car has moved by the time
  a command lands. The simulator models this as an action delay and the
  planner rolls the state forward through in-flight actions before planning.
- **A cheap 30 fps webcam.** Perception is colour-based and the car is kept
  slow so that motion blur stays small.

## Layout

| Path | What it is |
|---|---|
| `mustang/protocol.py` | Packet format, status decoding, device discovery |
| `mustang/car.py` | Async BLE driver that resends the latest command at 25 Hz and stops the car on exit |
| `mustang/camera.py` | Threaded webcam capture |
| `mustang/keys.py` | Cross-platform held-key reading |
| `mustang/vision.py` | Tape segmentation, car pose, car's-eye view |
| `mustang/controllers.py` | Teleop, line follower, and the CNN driving policy |
| `mustang/sim.py`, `planner.py`, `policy.py`, `episode.py` | Simulator, sampling MPC planner, MLP policy, episode runner |
| `drive.py` | Main loop: camera, perception, controller, car; records demonstrations |
| `calibrate.py`, `mustang/calib.py` | Scripted moves that measure speed, delay and turning radius from the camera |
| `train_bc.py` | Trains the CNN on recorded demonstrations |
| `train_policy.py` | Trains the MLP in simulation by imitating the planner |
| `wasd.py`, `car_probe.py`, `ble_scan.py` | Keyboard driving and BLE diagnostics |

## Running it

Windows or macOS, Python 3.11 or newer, a Bluetooth adapter. On macOS the
terminal needs Bluetooth, Camera and Input Monitoring permission.

```
python -m venv .venv
.venv\Scripts\activate                        # macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests                        # no hardware needed
```

With the car switched on and the phone app closed:

```
python car_probe.py --test lights             # blink the headlights
python wasd.py                                # drive with WASD or arrow keys
```

With the webcam mounted over a taped track:

```
python drive.py --no-car                      # check perception only
python drive.py --controller teleop --record data/run1
python train_bc.py data/run1
python drive.py --controller nn
```

In simulation:

```
python train_policy.py
```

## Simulation

The simulator is a kinematic model with three-position steering, a speed lag
and a three-tick action delay. Its parameters are estimates; they have not yet
been fitted to logs from the real car. The task is to visit two named objects
in order in a 1.2 x 0.7 m arena without touching anything.

The planner reached both objects in 39 of 40 random scenes (one timeout, no
collisions), with a median time of 7.2 simulated seconds. Forty scenes is a
small sample; a larger evaluation is on the list.

## Roadmap

1. Run perception and the line follower on the real camera and car.
2. Record demonstrations and train the CNN policy on them.
3. Fit the simulator to real driving logs.
4. Replace the roof stickers with a learned pose tracker.
5. Open-vocabulary object detection and a local language model, so the car
   can be told "go from the box to the shampoo bottle".

## Note

This project is not affiliated with Maisto. The protocol notes describe what
the car accepts over the air so that it can be driven from other software; no
vendor code is included.
