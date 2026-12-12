# PDE4446 Vision System Coursework: Pan-Tilt Object Tracker

A pan-tilt camera rig that finds an object in its camera view and turns to keep it centred.
It tracks three objects:

1. an **orange ping pong ball**
2. a **mini soccer ball** (black and white panels)
3. a **pink square sticky note** (the non-spherical object)

Everything runs in real time (about 24 FPS) on a laptop CPU, using Python, OpenCV and NumPy.

---

## Contents

- [Hardware](#hardware)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [How to run](#how-to-run)
- [Controls](#controls)

---

## Hardware

```
Logitech C270 (on the rig) --> Laptop (Python + OpenCV) --> USB serial --> Arduino --> pan + tilt servos
```

| Part | Details |
|---|---|
| Camera | Logitech C270 mounted on the rig, used at 640x480 |
| Computer | Laptop running Python 3 and OpenCV |
| Controller | Arduino running the PanTiltSerial firmware |
| Link | USB serial, 115200 baud. Each command is `"<pan> <tilt>\n"` (values -1 to 1); the Arduino replies `OK` |
| Actuators | Pan and tilt servos |

## Repository structure

| File / folder | Purpose |
|---|---|
| `rig_tracker.py` | **Main program**: camera, detection, Kalman filter, PID control, rig |
| `two_ball_tracker.py` | The three object detectors, image-space Kalman tracking, drawing, click calibration |
| `pantilt_control.py` | World-frame Kalman filter and PID pointing controller |
| `pantilt_link.py` | Serial link to the Arduino, plus a virtual rig and a mock rig for testing without hardware |
| `rig_telemetry.py` | Per-run logs, summary metrics and plots |
| `rig_config.json` | Controller and rig calibration (gains, delays, home position) |
| `ball_settings.json` | Colour and shape thresholds for the detectors |
| `tools/` | Test tools: rig step-response test, offline detector replay on recordings |
| `docs/results/` | Test results: run table, step response, plots |
| `prototypes/` | The first single-file prototype |

## Installation

1. Install **Python 3.10 or newer** from [python.org](https://www.python.org/downloads/) (tick "Add Python to PATH").
2. Download this repository (**Code → Download ZIP**, then extract it) or clone it:
   ```
   git clone https://github.com/Havinesh-Kumar/PDE4446-Vision-System-Coursework.git
   cd PDE4446-Vision-System-Coursework
   ```
3. Install the required packages:
   ```
   pip install -r requirements.txt
   ```
   or individually:
   ```
   pip install opencv-python numpy pyserial matplotlib
   ```

## How to run

Plug in the rig's Arduino and camera, then run from the project folder:

```
python rig_tracker.py
```

The program finds the Arduino's serial port and the rig camera automatically. If no rig is connected, it starts a **virtual rig** on the laptop webcam instead, so the full loop can still be tested.

Other ways to run it:

| Command | What it does |
|---|---|
| `python rig_tracker.py --mode 2` | Start tracking the soccer ball (1 ping pong, 2 soccer, 3 sticky note, 4 all) |
| `python rig_tracker.py --rig serial` | Real rig only |
| `python rig_tracker.py --rig virtual --source 0` | Webcam with a simulated pan-tilt |
| `python rig_tracker.py --rig virtual --source recordings/clip.mp4` | Replay a recording |
| `python two_ball_tracker.py --source 0` | Detection only, no rig |

In VS Code, the `.vscode/launch.json` file has ready-made run configurations for each object.

### First run: calibrate the colours

Lighting changes how the camera sees each object, so calibrate once in your own lighting. This is done in the detection-only program, which saves the colour settings:

```
python two_ball_tracker.py --source rig
```

1. Press `1`, `2` or `3` to select an object.
2. Hold the object in view and **left-click on it**. The program measures its colour and sets the thresholds.
3. Repeat for the other objects, then press `w` to save them to `ball_settings.json`.

`rig_tracker.py` loads these settings at start. Clicking an object in `rig_tracker.py` also calibrates it, but only for that run.

## Controls

| Key | Action |
|---|---|
| `1` / `2` / `3` | Track the ping pong ball / soccer ball / sticky note |
| `4` | Track all three at once (the rig aims at the midpoint of those it sees; not used in the demo) |
| click | Calibrate the selected object's colour (for this run) |
| `space` | Tracking on / off |
| `c` | Centre the rig (go to the home position) |
| `h` | Make the current rig position the home position |
| `m` | Tracked-mask window on / off |
| `o` | Raw orange threshold window |
| `k` | Kalman filter + lead on / off (to compare) |
| `v` | Show the raw detection circle as well as the Kalman-filtered one |
| `t` / `y` | Rig tuning sliders / detection sliders |
| `x` / `z` | Flip pan / tilt direction |
| `r` | Start / stop recording (raw, overlay and mask videos in `recordings/`) |
| `s` | Snapshot |
| `w` | Save the rig tuning to `rig_config.json` |
| `q` / `Esc` | Quit |

Every run saves a log, a summary and a plot to `rig_logs/`.
