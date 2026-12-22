# One-trip checklist for the Mac

Everything a person has to do by hand at the Mac.

## Take downstairs

- The car, charged, and its charging cable.
- The webcam and something to hold it high and pointing straight down
  (the higher and more square-on, the better).
- Blue painter's tape.
- A ruler. Measure the car's length once (bumper to bumper, in mm) and pass
  it as `--car-length-mm` to `capture.py carscale`; the camera is calibrated
  from the car's size. Nominal is 116 mm.
- A lamp, if the room is dim. Blurry frames are the most likely problem and
  more light is the only fix.

## Set up the track

1. Tape the loop along the guide: `python capture.py guide` saves it as
   `data/frames/tape_guide.jpg`, and `python capture.py live` shows it over
   the camera. It is the gentlest loop that fits inside the area the car is
   allowed in; any smooth loop of about that size works. Measure its width
   across the floor once taped: a known size makes it a calibration target
   for the camera.
2. Mount the webcam so the whole circle is in frame. Once it is placed, do not
   move it: detection is tuned to that exact view.
3. Keep the yellow sticker on the hood, long side wheel to wheel.
4. Avoid direct sunlight or a lamp reflecting off the floor into the camera.

## One-time setup on the Mac

1. Check `git --version` works in Terminal. If macOS offers to install the
   command line developer tools, accept.
2. Check `python3 --version` says 3.11 or newer. If not, install Python from
   python.org or with Homebrew.
3. Install the GitHub command line tool (`brew install gh`, or the installer
   from cli.github.com), then run `gh auth login` and `gh auth setup-git`,
   signing in as the account that owns the repos. This is what lets the Mac
   send recordings to the private data repo.
4. `git clone https://github.com/jiacheng-fu/mustang-autonomy` and open a
   terminal in that folder.
5. When macOS asks, allow the terminal app (or VS Code, whichever runs
   the scripts) to use Bluetooth and the Camera. Then add it by hand under System
   Settings > Privacy & Security > Input Monitoring; macOS does not always
   ask for that one. Quit and reopen the app after granting.
6. Close the Maisto phone app, or turn Bluetooth off on the phone. The car
   only talks to one device at a time.

## When you will be needed

- To switch the car on and put it down in view.
- To tape the loop (see above).
- To drive laps with the arrow keys for the recording, both directions.

Everything else runs unattended with the camera watching: the empty-track
frame keeps itself up to date, `autocal.py` positions the car for each
calibration move and keeps it inside the allowed area, and the stop on Ctrl+C
is checked with the car on the floor rather than held.

## Before you leave the Mac

Run `python sync.py` and confirm what was sent. Once that
is done, everything recorded is available on the PC.
