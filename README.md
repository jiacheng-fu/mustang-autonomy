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
| Simulator and sampling-based MPC planner | Working in simulation; car model now fitted to real driving logs (`fit_sim.py`), on which the planner succeeds in 27 of 30 scenes |
| Coping with daylight and night: settled exposure, an empty-track frame that follows the light | Implemented and tested on recorded daytime frames; not yet driven in daylight |
| Start help for a weak car: kick with the wheels straight, harder in reverse and when not moving | Implemented in the driver and in `autocal.py`; not yet run on the car |
| Tape guide (`capture.py live`, `capture.py guide`) | Computed from the allowed area and the measured turning radius; no tape down yet |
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
  slow so that motion blur stays small. The camera sets its exposure for the
  bright window in view, so the floor is nearly black (about 22 out of 255) by
  day and by lamplight alike, and the exposure cannot be fixed from macOS.
- **A weak car.** It needs more throttle to pull away than to keep rolling,
  more with the wheels turned and more again in reverse, then takes about two
  seconds to reach speed. Starts get a brief kick with the wheels straight.

## Layout

| Path | What it is |
|---|---|
| `mustang/protocol.py` | Packet format, status decoding, device discovery |
| `mustang/car.py` | Async BLE driver that resends the latest command at 25 Hz and stops the car on exit |
| `mustang/camera.py` | Threaded webcam capture; waits for the exposure to settle |
| `mustang/keys.py` | Cross-platform held-key reading |
| `mustang/vision.py` | Tape segmentation, car pose, car's-eye view, an empty-track frame that keeps up with the light |
| `mustang/controllers.py` | Teleop, line follower, and the CNN driving policy |
| `mustang/sim.py`, `planner.py`, `policy.py`, `episode.py` | Simulator, sampling MPC planner, MLP policy, episode runner |
| `drive.py` | Main loop: camera, perception, controller, car; records demonstrations |
| `calibrate.py`, `mustang/calib.py` | Scripted moves that measure speed, delay and turning radius from the camera |
| `autocal.py`, `mustang/arena.py` | The same moves with nobody placing or catching the car: it positions itself, inside an allowed area |
| `capture.py` | Camera and detection inspection, a live view with the tape guide; stores tuned values |
| `mustang/camcal.py` | Camera scale, height and tilt from the car's known size |
| `selfcheck.py` | Runs the whole pipeline on a drawn track, no hardware |
| `sync.py` | Moves recordings and weights between machines through a private repo |
| `train_bc.py` | Trains the CNN on recorded demonstrations |
| `train_policy.py` | Trains the MLP in simulation by imitating the planner |
| `fit_sim.py` | Fits the simulator's car model to real driving logs |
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
python drive.py --no-car --seconds 10         # (no car needed) how often the camera finds the car
```

With the webcam mounted over a taped track:

```
python capture.py list                        # find the webcam, then: capture.py set --camera N
python capture.py live                        # live view: detection, allowed area, where to lay the tape
python capture.py background                  # empty track; keep one per lighting (background_night.png, ...)
python capture.py carscale                    # scale, camera height and tilt from the car's size; repeat at 5+ spots
python capture.py check                       # writes an annotated image of what was detected
python calibrate.py                           # measure speed, delay, turning radius (someone places the car)
python autocal.py --show                      # or unattended: check the allowed area in arena.json first,
python autocal.py --sim                       #   dry-run it against a simulated car,
python autocal.py                             #   then let the car calibrate itself
python drive.py --controller line
python drive.py --controller teleop --record data/run1   # arrow keys; also saves frames for a pose tracker
python train_bc.py data/run1
python drive.py --controller nn
python sync.py -m "run1"                      # send recordings and weights to the other machine
```

In simulation:

```
python fit_sim.py                             # fit the car model to the driving logs in data/calib
python train_policy.py                        # uses the fitted model if there is one (--params guess: not)
```

## Simulation

The simulator is a kinematic model with three-position steering, a speed lag,
an optional steady coasting deceleration and an action delay. The task is to
visit two named objects in order in a 1.2 x 0.7 m arena without touching
anything.

`CarParams()` holds the first guesses; `CarParams.fitted()` holds values that
`fit_sim.py` fitted to about seven minutes of real driving (keyboard and
unattended, one evening, the unattended part at 13% battery). It runs the model
through one-second stretches of the logs and tunes it until it ends where the
car did: after one second it is off by a median 28 px (about 4 cm), against
104 px for the guesses. The fit: a full-lock radius of about 0.20 m (the guess
was 0.25), a time constant of 1.5 s to pick up speed (0.15), coasting to a stop
at about 0.5 m/s^2, a steady 0.49 m/s at the cruising throttle, and about
0.1 s of delay before the speed starts to change. Metres use a provisional
camera scale.

With the guesses the planner reached both objects in 30 of 30 random scenes,
median 8.6 simulated seconds. The fitted car barely moves within the planner's
original 1.6 s horizon (1 of 15 scenes), so the horizon now scales with the
car's time constant: 2.9 s for the fitted car, which succeeds in 27 of 30
scenes with a 60 s limit (median 16.5 s); the misses are slow, dithering runs.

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
