# mustang-autonomy

[![tests](https://github.com/jiacheng-fu/mustang-autonomy/actions/workflows/tests.yml/badge.svg)](https://github.com/jiacheng-fu/mustang-autonomy/actions/workflows/tests.yml)
[Write-up](https://brianfu.dev/mustang/) · [Protocol](docs/protocol.md) · [Results](#status)

Off-board self-driving for a stock Bluetooth toy car. The car is a Maisto Tech
1:41 Ford Mustang: no sensors, no onboard compute, no SDK, and normally driven
from a phone app. Here a PC does everything. An overhead webcam watches the
floor, software finds the car and the track, a controller (classical or a
neural network) picks steering and throttle, and commands go to the car over a
Bluetooth Low Energy protocol recovered by reverse-engineering the vendor app.
The car is unmodified apart from a sticker on its hood and a piece of cloth
taped to its roof.

![The car lapping a taped loop with a neural network steering](docs/demo.gif)

One lap of a hand-taped loop, three times real speed. A small CNN picks the
steering from the camera's view of the tape (the L / - / R boxes show what it
sent); the throttle bursts and the safety stops come from the classical
follower it learned from. The green marker is the learned car finder, run on
the recording afterwards: it has not yet been used for driving.

The story of the project, with the results in one place: [brianfu.dev/mustang](https://brianfu.dev/mustang/).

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
| Perception: tape track, car's-eye view | Verified on the real camera: a hand-taped loop of straight pieces, about 2.9 m round, is read from the empty-floor frame and followed for 32 laps |
| Tape following (`autocal.py --plan track`): pure pursuit in short throttle bursts, stopping and turning on the spot when a bend is too tight | Verified on the car: 3 laps anticlockwise in 95 s with 1 stop, 3 clockwise in 130 s with 6 stops. The simpler follower in `drive.py --controller line` has not been run on the car |
| Camera calibration from the car's outline (scale, height, tilt) | Tried on the real camera at night and failed: the car's dark nose and tail vanish into the dark floor. Needs daylight or a lamp |
| Calibration moves (speed, delay, turning radius) | Run on the car in two unattended sessions (`autocal.py`): full-lock radius about 0.19 m left and 0.18 m right, 0.52 m/s at the cruising throttle |
| Unattended calibration: the car drives itself to where each move fits and stays inside a marked area | Verified on the car (three sessions), including getting itself out of a corner; safety checks also run in simulation in the tests |
| Turning on the spot: back and forth on opposite locks, half-radius legs started on the lock | Verified on the car: a half turn keeps both ends of the car within 100 to 125 px (about 16 to 19 cm) of where it started, against about 280 px for a full-lock U-turn, in 6 to 7 s |
| Stopping when the driving process gets Ctrl+C | Verified on the car: the process exits 0.23 s after the signal and the car is at rest 0.41 s after it. Esc not yet tested |
| CNN steering learned from the tape follower (behaviour cloning, four DAgger rounds) | Verified on the car: the network steered for about 22 laps while the follower kept throttle, stop checks and recovery. 27,908 samples recorded. On a session it never saw, the network picks the follower's steering in 93% of frames; all but 1 of 399 misses are straight against a turn, not left against right. It has not driven without the follower's safety checks, nor on a second track |
| Simulator and sampling-based MPC planner | Working in simulation. The car model (push, friction, drag, and a motor power per recording) is fitted to real driving logs with `fit_sim.py`: a median 14 px off after one second on stretches it never saw. On that car the planner reaches both objects in 60 of 60 random scenes |
| Coping with daylight and night: settled exposure, an empty-track frame that follows the light | Driven in daylight and at dusk. The colour ranges still had to be retuned by hand between the two |
| Start help for a weak car: kick with the wheels straight, harder in reverse and when not moving | Run on the car in `autocal.py`: the first kick broke it away in all 36 starts of the turning test, at full lock and in reverse, at 37% battery. Not yet run in `drive.py` |
| Tape guide (`capture.py live`, `capture.py guide`) | Computed from the allowed area and the measured turning radius. The track that was laid was taped by hand, not from the guide |
| Learned car finder (`mustang/posenet.py`, 408,000 parameters): position and heading straight from the camera frame, no colour ranges to tune | Trained on 5,654 recorded frames labelled by the colour detector, scored on a dusk session kept out of training (1,373 frames): car found in every frame, position a median 0.9 px from the colour detector's (95% within 2.7 px), heading a median 1.3 degrees off (90% within 4). It also finds the car in all 305 recorded frames where the colour detector lost it. 17 ms per frame on four CPU cores; a half-width 8-bit copy takes 1.8 ms in 117 kB ([below](#making-the-car-finder-small)). Same room, camera position and car markings as its training data; not yet run on the live camera or used for driving |
| MLP policy distilled from the planner (DAgger) | Trained in simulation on the GPU, 2,048 scenes at a time: reaches both objects in 84.9% of 2,000 new scenes against the planner's 98.2%, so not yet a replacement |
| Driving from a typed instruction (`command.py`): a local language model lists the objects to visit, an open-vocabulary detector finds them in the camera frame, and the car drives to each | Implemented, not yet run on the car. The language model gets 27 of 30 test instructions right. The detector has found a chair, a sock and a door in this camera's frames, and nothing has yet been placed on the floor for it. With a simulated car and camera, 200 random instructions over two or three objects: 93% of 410 visits reached, stopping a median 82 px (about 13 cm) short; the car's centre crossed an object's edge in 1 of the 200 |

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
  more with the wheels turned and more again in reverse, then takes about a
  second to pick up speed. Starts get a brief kick, with the wheels straight
  where that is safe. The kick also means it covers 40 to 60 px before it can
  be stopped, which is what limits how tightly it can turn on the spot.
- **A wide turning circle.** About 0.19 m at full lock, more than the car's
  length. Turning round in less room takes several short legs, forward on
  one lock and back on the other; half a turning radius per leg, started on
  the lock, roughly halves the room a U-turn needs.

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
| `mustang/batchsim.py` | The simulator, a tree planner and the episode runner on tensors: thousands of scenes at once on a GPU |
| `drive.py` | Main loop: camera, perception, controller, car; records demonstrations |
| `calibrate.py`, `mustang/calib.py` | Scripted moves that measure speed, delay and turning radius from the camera |
| `autocal.py`, `mustang/arena.py` | The same moves with nobody placing or catching the car: it positions itself, inside an allowed area |
| `capture.py` | Camera and detection inspection, a live view with the tape guide; stores tuned values |
| `mustang/camcal.py` | Camera scale, height and tilt from the car's known size |
| `selfcheck.py` | Runs the whole pipeline on a drawn track, no hardware |
| `sync.py` | Moves recordings and weights between machines through a private repo |
| `train_bc.py` | Trains the CNN on recorded demonstrations |
| `mustang/posenet.py`, `train_pose.py` | A small network that finds the car in a camera frame, and its training on recorded frames |
| `pose_check.py` | Runs that network next to the colour detector on the camera or a recording; sends nothing to the car |
| `compress_pose.py` | The width, distillation, pruning and 8-bit study of that network |
| `command.py`, `mustang/language.py` | Driving from a typed instruction: language model, open-vocabulary detector, then the calibration's driving loop |
| `train_policy.py` | Trains the MLP in simulation by imitating the tree planner, on the GPU |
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

From a typed instruction (needs `pip install transformers scipy`; not yet run on the car):

```
python command.py "go to the mug, then the shoe" --look   # what it understood and found; sends nothing
python command.py "go to the mug, then the shoe" --sim --objects "mug:400,300,30;shoe:900,450,40"
python command.py "go to the mug, then the shoe"          # drives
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
`fit_sim.py` fitted to real driving: keyboard laps, unattended calibration
sessions and 32 laps of a taped loop, 14,281 one-second stretches in all. It
runs the model through each stretch and tunes it until it ends where the car
did.

The car is modelled along its heading as the motor's push, minus a constant
friction, minus a drag that grows with speed, and from rest it moves only if
the push beats the friction. An earlier version treated any throttle as the
motor winning, which fitted steady cruising well and then fell apart on the
taped loop, where the car is driven in short strong bursts with a throttle
between them too weak to move it: that model read the bursts as a car with
half its real top speed. Each recording also gets its own motor power, since
the same throttle gives less as the battery drains.

On stretches the fit never saw, the model is off by a median 14 px (about
2 cm) after one second, 90% within 36 px. With a single motor power for every
recording it is 22 px, and with the first guesses 136 px. The fitted powers
fall steadily through the afternoon of laps, from 1.17 times typical in the
first session to 0.74 in the last, which is the battery. At typical power the
fit gives a full-lock radius of about 0.17 m (the guess was 0.25), friction of
0.38 m/s^2, a steady 0.26 m/s at the cruising throttle, and 0.18 s of delay
before a throttle change is felt. A throttle offset under 0x12 does not keep
the car rolling. Metres use a provisional camera scale.

The planner has to look far enough ahead to contain a turn round, the slowest
thing the car does. It now plans about three U-turns ahead (`planner.horizon`):
7 s for this car. On 60 random scenes, with 60 s to visit both objects, it
reached both in 43 looking 5.4 s ahead, 56 at 6.3 s and all 60 at 7.4 s.

Distilling the planner into the MLP is partly there: the network reaches both
objects in 84.9% of 2,000 new scenes, against 98.2% for the planner it copies.

The first attempts stalled at 72%. The sampling planner draws random plans and
carries its distribution from tick to tick, so the same state can get
different actions on different calls, and the network never fitted more than
about 73% of its own training labels. Giving the network its last action as
an input made it worse (66%): it learns to repeat itself. Training longer
with a wider network peaked at 69% and fell back.

What moved it was a second planner and a simulator on the GPU
(`mustang/batchsim.py`). The tree planner scores every plan in a fixed tree,
six actions at each of five levels, 7,776 plans per state, and keeps nothing
between calls, so its answer is a function of the state. It drives as well as
the sampling one (98.2% of 2,000 scenes). Every scene is a row of a tensor,
and an RTX 5080 plans about 4,500 states a second, which is 35 million
simulated plans. The network is trained on the cost of all six actions, so
two actions that are nearly as good both count as right, on each state and
its mirror image, with a penalty for any action whose every plan crashes.

| Training | Scenes | Reached both | Collided | Out of time |
|---|---|---|---|---|
| Sampling planner as teacher, CPU | 120 | 72% | 27 | 7 |
| Tree planner as teacher, GPU, 1,024 scenes a round | 2,000 | 77.5% | 244 | 206 |
| The same with 2,048 scenes a round, mirrored states, crash penalty | 2,000 | 84.9% | 54 | 248 |
| The tree planner itself | 2,000 | 98.2% | 10 | 26 |

Consistent labels were needed but were not the whole problem. A larger
network memorises the scenes it trained on (84% agreement with the planner)
and does no better on new ones (about 62%), so what it lacks is variety of
scenes. Collisions are down to under 3% of drives. What remains is drives
that never arrive within 60 s, and why has not been looked into.

## Driving from an instruction

    python command.py "go to the shoe, but first stop at the red box"

Three stages, all running locally:

1. **Words to a list.** A 3-billion-parameter instruction model
   (Qwen2.5-3B-Instruct) is asked for the objects to visit, in order, as a JSON
   list. On 30 test instructions written for this (`tests/commands.json`:
   reorderings such as "before you go to the book, visit the mug", indirect
   names such as "the thing you drink coffee from", repeats, things that are
   not instructions) it gets 27 right. The 1.5B model gets 25, the 0.5B model
   20, and splitting the sentence on "then" and commas, with no model, 11.
2. **Names to places.** OWLv2, an open-vocabulary detector, is given each name
   and the camera frame, brightened because this camera leaves the floor
   nearly black. It has never been trained on these objects or this room.
3. **Places to driving.** The objects are cut out of the allowed area and the
   car drives to each through the unattended calibration's driving loop, which
   has run on the car: it checks before every packet that the car could still
   stop inside the area, and never drives blind. Steering looks two arcs
   ahead, so the car can go round an object in its way.

![Objects found by name in a frame from the overhead camera](docs/command_found.jpg)

The detector on a real frame, asked for "office chair" and "door".

None of this has run on the car. Against the simulated car and camera that
the calibration code is tested with (latency, missed frames, a wandering
heading error), 200 random instructions over two or three objects came to 410
visits. The car reached 93% of them, stopping a median 82 px short of the
object, about 13 cm. The rest ended in back-and-forth manoeuvring that gave
up. In one of the 200 runs the car's centre crossed the edge of an object it
was passing, so on the real floor it will sometimes clip one.

## Making the car finder small

`compress_pose.py` takes the learned car finder and tries four ways of making
it cheaper: fewer channels, distillation from the full network, pruning, and
8-bit weights. Every version is scored on the same recording session, which
none of them trained on (1,373 frames), and timed on four CPU threads with
ONNX Runtime. All of them find the car in every frame.

![Error against CPU time for each version of the car finder](docs/compression.png)

| Network | CPU time per frame | File | Position, median / 95% | Heading, median / 90% |
|---|---|---|---|---|
| Full (width 96) | 17.2 ms | 1,595 kB | 0.9 / 2.7 px | 1.3 / 4.0 deg |
| Half width | 4.2 ms | 403 kB | 1.0 / 2.8 px | 1.7 / 4.8 deg |
| Quarter width | 2.0 ms | 104 kB | 1.3 / 3.5 px | 2.5 / 6.5 deg |
| Eighth width | 1.1 ms | 36 kB | 1.5 / 4.5 px | 3.0 / 9.2 deg |
| Full, 90% of weights pruned | 16.8 ms | 286 kB zipped | 1.1 / 3.0 px | 1.8 / 5.0 deg |
| Full, 8-bit | 4.8 ms | 420 kB | 0.9 / 2.7 px | 1.7 / 4.2 deg |
| **Half width, 8-bit** | **1.8 ms** | **117 kB** | **1.0 / 2.7 px** | **1.9 / 5.4 deg** |
| Quarter width, 8-bit | 1.2 ms | 40 kB | 1.3 / 3.4 px | 2.6 / 6.7 deg |

What came out of it:

- Half the width with 8-bit weights is the one to use: nine times faster and
  fourteen times smaller than the full network, with the same position error
  and about a degree more on heading.
- Distillation did not help. At every width the network trained on the
  teacher's outputs was worse than the same network trained on the labels
  (half width: 3.4 px against 2.8 at the 95% mark). The labels here are
  already clean and plentiful, so the teacher has little to add.
- Pruning 75% of the weights costs nothing in accuracy and 90% costs little,
  but zeroed weights scattered through a layer are still multiplied, so it
  saves download size and no time.
- 8-bit weights stop paying at the smallest size: the eighth-width network is
  slower in 8-bit (1.8 ms) than in floating point (1.1 ms).

The full table is in [docs/compression_table.md](docs/compression_table.md).
None of these has run on the live camera yet.

## Roadmap

1. Run perception and the line follower on the real camera and car.
2. Record demonstrations and train the CNN policy on them.
3. Fit the simulator to real driving logs.
4. Drive with the learned car finder in place of the colour detector, then
   train it on the car without the sticker and the cloth.
5. Run `command.py` on the car: a typed instruction, objects on the floor
   found by name, and the car driving to each.

## Note

This project is not affiliated with Maisto. The protocol notes describe what
the car accepts over the air so that it can be driven from other software; no
vendor code is included.
