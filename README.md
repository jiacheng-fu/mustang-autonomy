# mustang-autonomy

Off-board self-driving for a stock Bluetooth toy car. The car is a Maisto Tech
1:41 Ford Mustang: no sensors, no onboard compute, no SDK, and normally driven
from a phone app. Here a PC does everything. An overhead webcam watches the
floor, software finds the car and the track, a controller (classical or a
neural network) picks steering and throttle, and commands go to the car over a
Bluetooth Low Energy protocol recovered by reverse-engineering the vendor app.
The car is unmodified apart from a sticker on its hood and a piece of cloth
taped to its roof.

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
| Perception: car pose from a yellow hood sticker and a light cloth on the roof | Verified on the real camera at night: car found in about 97% of frames while driving, heading within about 10 degrees in nine frames out of ten |
| Perception: tape track, car's-eye view | Implemented; tested on synthetic frames, not yet on the real camera (no tape down yet) |
| Line-following controller | Implemented; unit-tested, not yet run on the car |
| Camera calibration from the car's outline (scale, height, tilt) | Tried on the real camera at night and failed: the car's dark nose and tail vanish into the dark floor. Needs daylight or a lamp |
| Calibration moves (speed, delay, turning radius) | Run on the car once, unattended, at low battery (`autocal.py`) |
| Unattended calibration: the car drives itself to where each move fits and stays inside a marked area | Verified on the car (one session, seven moves); safety checks also run in simulation in the tests |
| Demonstration recording and CNN behaviour cloning | Implemented; works end to end on a drawn track, no real data collected yet |
| Simulator and sampling-based MPC planner | Working in simulation |
| MLP policy distilled from the planner (DAgger) | Trained in simulation; reaches about 73% success against the planner's 99%, so not yet a usable replacement |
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
| `autocal.py`, `mustang/arena.py` | The same moves with nobody placing or catching the car: it positions itself, inside an allowed area |
| `capture.py` | Camera and detection inspection without a window; stores tuned values |
| `mustang/camcal.py` | Camera scale, height and tilt from the car's known size |
| `selfcheck.py` | Runs the whole pipeline on a drawn track, no hardware |
| `sync.py` | Moves recordings and weights between machines through a private repo |
| `train_bc.py` | Trains the CNN on recorded demonstrations |
| `train_policy.py` | Trains the MLP in simulation by imitating the planner |
| `wasd.py`, `car_probe.py`, `ble_scan.py` | Keyboard driving and BLE diagnostics |

## Running it

Windows or macOS, Python 3.11 or newer, a Bluetooth adapter. On macOS the
terminal needs Bluetooth, Camera and Input Monitoring permission.
[docs/mac-checklist.md](docs/mac-checklist.md) lists the manual setup.

```
python -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests                        # no hardware needed
python selfcheck.py                           # whole pipeline on a drawn track, about a minute
```

With the car switched on and the phone app closed:

```
python car_probe.py --test lights             # blink the headlights
python wasd.py                                # drive with WASD or arrow keys
```

With the webcam mounted over a taped track:

```
python capture.py list                        # find the webcam, then: capture.py set --camera N
python capture.py background                  # empty track
python capture.py carscale                    # scale, camera height and tilt from the car's size; repeat at 5+ spots
python capture.py check                       # writes an annotated image of what was detected
python calibrate.py                           # measure speed, delay, turning radius (someone places the car)
python autocal.py --show                      # or unattended: check the allowed area in arena.json first,
python autocal.py --sim                       #   dry-run it against a simulated car,
python autocal.py                             #   then let the car calibrate itself
python drive.py --controller line
python drive.py --controller teleop --record data/run1
python train_bc.py data/run1
python drive.py --controller nn
python sync.py -m "run1"                      # send recordings and weights to the other machine
```

In simulation:

```
python train_policy.py
```

## Simulation

The simulator is a kinematic model with three-position steering, a speed lag
and a three-tick action delay. Its parameters are estimates; they have not yet
been fitted to logs from the real car. The first measurements of the real car
(one session at low battery, with a provisional camera scale) differ: a
full-lock radius of about 0.19 m rather than 0.25, about 2 s to reach speed
rather than 0.15, and 0.30 to 0.36 s from command to visible motion. The task is to visit two named objects
in order in a 1.2 x 0.7 m arena without touching anything.

The planner reached both objects in 39 of 40 random scenes (one timeout, no
collisions), with a median time of 7.2 simulated seconds. Forty scenes is a
small sample; a larger evaluation is on the list.

Distilling the planner into the MLP does not work well yet. Over 300 scenes
per round the planner succeeded in 99%, while the network driving on its own
reached 73 to 75% after two rounds of DAgger and stopped improving. It agrees
with the planner's action on only about 55% of states, which is partly
expected (the planner samples, so its choices are not a clean function of the
state) and is the thing to fix.

## Roadmap

1. Run perception and the line follower on the real camera and car.
2. Record demonstrations and train the CNN policy on them.
3. Fit the simulator to real driving logs.
4. Replace the sticker and the cloth with a learned pose tracker.
5. Open-vocabulary object detection and a local language model, so the car
   can be told "go from the box to the shampoo bottle".

## Note

This project is not affiliated with Maisto. The protocol notes describe what
the car accepts over the air so that it can be driven from other software; no
vendor code is included.
