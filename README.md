# PDE4446 Vision System Coursework: Pan-Tilt Object Tracker

A pan-tilt camera rig that finds an object in its camera view and turns to keep it centred.
It tracks three objects:

1. **Object A**: an orange ping pong ball
2. **Object B**: a mini soccer stress ball (black and white panels)
3. **Object C**: a pink square sticky note (the non-spherical object of my choice)

Everything runs in real time (about 24 FPS) on a laptop CPU, using Python, OpenCV and NumPy.

## Demo video

[![Demo video](https://img.youtube.com/vi/xjDai5oywzQ/hqdefault.jpg)](https://youtu.be/xjDai5oywzQ)

**Watch on YouTube: https://youtu.be/xjDai5oywzQ**

The video covers the overview of the solution, the methods used for each object, and the system running on the pan-tilt rig.

## GitHub repository link

https://github.com/Havinesh-Kumar/PDE4446-Vision-System-Coursework.git

---

## Contents

- [Screenshots](#screenshots)
- [Hardware](#hardware)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [How to run](#how-to-run)
- [Controls](#controls)
- [How I approached it](#how-i-approached-it)
- [How the system works](#how-the-system-works)
- [Techniques used and why](#techniques-used-and-why)
- [Tracking and rig control](#tracking-and-rig-control)
- [Effect of lighting conditions](#effect-of-lighting-conditions)
- [Results](#results)
- [Limitations and future work](#limitations-and-future-work)

---

## Screenshots

Frames from the demo video, taken during the final test session on the real rig. Each one shows the same moment from three views:

- **left, tracker screen**: the detected object (coloured outline), the image centre (white cross) and the green arrow showing where the rig is aiming. The small window is the tracked mask: the object's pixels after the morphological clean-up. At the bottom are the rig status, the commands sent, the serial link quality and a live graph of pan (orange), tilt (blue) and centring error (white).
- **top right, third-person view**: the pan-tilt rig turning to follow the object.
- **bottom right, rig camera (raw)**: the unprocessed image from the camera on the rig.

**Ping pong ball**: colour segmentation and circle fit

![Ping pong ball being tracked](docs/images/ping_pong_ball.jpg)

**Soccer ball**: circle with the black and white panel pattern

![Soccer ball being tracked](docs/images/soccer_ball.jpg)

**Pink sticky note**: the rotated rectangle follows the note as it turns

![Pink sticky note being tracked](docs/images/sticky_note.jpg)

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
| `tools/` | Test tools: rig step-response test, offline detector replay and Kalman filter check on recordings |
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

---

## How I approached it

1. **Prototype first.** I started with a single script that detected the objects on a webcam (`prototypes/`). Once detection worked, I split it into separate parts for detection, tracking, control and the serial link, so each part could be tested on its own.
2. **One cue per object.** Each object looks different, so each gets the method that suits it best: colour for the ping pong ball, shape and panel pattern for the soccer ball, colour plus rectangle shape for the sticky note.
3. **Test without the rig first.** The virtual rig simulates the pan-tilt by moving a crop window over the webcam image. This let me test the whole control loop before using the hardware.
4. **Test on real footage.** I recorded the rig camera and replayed the clips through the detectors (`tools/replay_eval.py`), so changes could be compared on the same frames.
5. **Measure the rig.** I stepped the servos and measured how the image moved (`tools/stepcal.py`). This gave the real delay and speed of the rig, which I used to tune the controller.

## How the system works

```mermaid
flowchart LR
    A[Camera] --> B[Find the object] --> C[Kalman filter] --> D[PID controller] --> E[Arduino] --> F[Servos]
```

1. **Camera**: the rig camera gives about 25 frames per second.
2. **Find the object**: the detector for the selected object finds its position in the frame (`two_ball_tracker.py`).
3. **Kalman filter**: smooths the position and predicts it when a frame is missed (`two_ball_tracker.py`, `pantilt_control.py`).
4. **PID controller**: turns the distance from the frame centre into pan and tilt commands between -1 and 1 (`pantilt_control.py`).
5. **Arduino**: the commands are sent over USB serial and the servos move the camera (`pantilt_link.py`).

The screen shows each step: the detection, the frame centre, the commands sent and the link status. Every frame is also written to a log (`rig_telemetry.py`).

## Techniques used and why

### Pre-processing (all objects)

| Step | What it does | Why |
|---|---|---|
| Resize to 640 px wide | Smaller image for processing | Keeps the frame rate high |
| Gaussian blur (5x5) | Smooths sensor noise | Fewer false single pixels in the colour masks |
| HSV colour space | Separates colour (hue) from brightness (value) | Hue stays stable when the light gets brighter or darker, unlike RGB |

### Morphological operations

| Operation | What it does | Why it is used |
|---|---|---|
| **Opening** (erosion then dilation) | Removes small specks | Gets rid of isolated false-colour pixels in the background |
| **Closing** (dilation then erosion) | Fills small holes and gaps | Fills the hole left by the shiny highlight on the ball and gaps from fingers on the note |
| **Elliptical 5x5 kernel** | Round structuring element | Keeps round edges round (a square kernel makes corners on a circle) |
| **Largest contour, filled** | Keeps only the main object region | Gives a solid, clean mask of the tracked object |

Erosion and dilation are not used on their own: they are applied in pairs (opening and closing), which keeps the object at its original size.

### Object 1: ping pong ball (colour segmentation)

1. **HSV threshold** for orange (hue 13-30). The range was measured on the rig camera and can be recalibrated by clicking the ball.
2. **Opening, then closing (x2)** to clean the mask.
3. **Contours → circle** with `minEnclosingCircle`. If a finger breaks the outline, the circle is refitted with **RANSAC**, which ignores points that do not lie on the circle.
4. **Checks**: how much of the circle is filled, circularity, no orange around it, and a clear round edge.
5. **Otsu thresholding on saturation** splits the ball from the hand when they merge into one blob: the ball is much more saturated than skin.

**Why:** nothing else in the scene is this orange, so colour is the fastest and most reliable cue. The shape checks catch the cases where colour alone fails.

### Object 2: soccer ball (shape and panel pattern)

1. **Candidates** from `HoughCircles` (round outlines) and from round blobs of white, grey and black pixels (cleaned with opening x2 and closing x3).
2. **Otsu thresholding** on each candidate splits it into light and dark panels. This adapts to the lighting, because the threshold is computed for each candidate.
3. **Panel check**: the dark patches must be convex pentagons (`convexHull`, `approxPolyDP`). Hair, faces and shirt prints give ragged shapes and are rejected.
4. **Canny edges** snap the circle to the ball's real outline before a final check.

**Why:** the ball is black and white, the same as walls, shirts and hair, so colour cannot separate it. Its round outline and pentagon pattern are what make it unique.

### Object 3: pink sticky note (colour and rectangle shape)

1. **HSV threshold** for pink, plus washed-out pink that touches it (for brightly lit notes).
2. **Opening, then closing (x2)**.
3. **Contours → `minAreaRect`**: the smallest rotated rectangle, so the outline turns with the note.
4. **Checks**: the blob fills its rectangle, the sides are nearly equal, it is convex, and it has about four corners.

**Why:** pink is easy to find, but other things can be pink too. The note's flat square shape rules out pink balls, clothing and skin.

### Techniques considered but not used

| Technique | Why not |
|---|---|
| ORB features | The balls are small, smooth and repetitive, so they give few distinctive keypoints |
| Haar cascades | Need thousands of labelled training images and only give a box, not a mask |
| Deep learning (e.g. YOLO) | One generic "sports ball" class for both balls, slower on a CPU, and harder to explain and tune |

## Tracking and rig control

- **Kalman filter (image)**: state `x, y, vx, vy`. It smooths the jitter in the detections and predicts the position through short misses (for example motion blur). An object is only tracked after **3 detections in a row**, so a single false detection never moves the rig.
- **Kalman filter (world frame)**: the object's position is tracked relative to the rig, so the rig's own movement is not mistaken for object movement.
- **Lead**: the rig aims slightly ahead of the object to make up for the ~0.16 s delay of the camera and servos.
- **PID + feed-forward**: turns the error from the image centre into pan and tilt commands, with limits on speed and acceleration for smooth movement.
- **Serial link** (`pantilt_link.py`):
  - every command is limited to the range -1 to 1
  - commands are sent at a steady 30 per second, always the newest one, so the Arduino is never flooded
  - each command waits for the Arduino's `OK` reply; missing replies are counted and shown on screen
  - if the object is lost, the rig holds still instead of moving
  - if the USB cable is unplugged, the program keeps running and reconnects

The controller was tuned from the measured step response. Using the real delay instead of the first guess reduced the median centring error from 0.21 to 0.07 of the frame (see [results](docs/results/README.md)).

**Effect of the Kalman filter**, measured by replaying the recorded final session (`tools/kalman_eval.py`):

| Object | Missed frames filled in by the prediction | Less shaky position |
|---|---|---|
| Ping pong ball | 61 | 30% |
| Soccer ball | 66 | 19% |
| Pink sticky note | 101 | 13% |

The `k` key switches the Kalman filter off and on while the program runs, to see the difference.

## Effect of lighting conditions

Lighting was the biggest cause of detection problems. These are the effects I saw and how the system handles them:

| Lighting effect | What happens | How it is handled |
|---|---|---|
| **Warm or yellow light** | Skin turns orange enough to pass the ping pong colour test, so the hand merges with the ball | Tighter hue and saturation range measured on the rig camera; Otsu on saturation splits the ball from the hand |
| **Bright light / over-exposure** | The lit side of the ball turns yellowish and pale; the pink note loses saturation | Very bright, slightly yellower pixels count as ball, and pale pink counts as note, but only where they touch clearly coloured pixels |
| **Shadows** | The underside of the ball gets darker | Darker pixels of the same hue are accepted if they are connected to the ball |
| **Changing brightness** | White soccer panels can look anywhere from very bright to mid-grey | Otsu threshold computed per candidate, so there is no fixed brightness value |
| **Camera auto-exposure and white balance** | Colours shift when the scene changes | Click calibration in the current lighting, saved with `w` |
| **Dim light** | More noise and more motion blur (longer exposure) | Gaussian blur and opening reduce noise; the Kalman filter bridges blurred frames |
| **Bright window behind the object** | The object becomes a dark silhouette and loses its colour | Not handled: avoid backlighting |

**Best conditions:** even, bright indoor light from in front of or above the object, with no strong light source behind it.

## Results

From the final recorded session on the real rig, while each object was selected:

| Object | Detected | Median centring error | FPS |
|---|---|---|---|
| Ping pong ball | 65% of frames (99% during the demo clip) | 0.14 of frame | 25 |
| Soccer ball | 84% of frames (93% during the demo clip) | 0.15 of frame | 24 |
| Pink sticky note | 90% of frames (97% during the demo clip) | 0.13 of frame | 25 |

Serial link: 20,030 commands sent, 100% acknowledged with `OK`, about 4 ms round trip.

**How these were measured:** every run writes a log with one row per frame (`rig_logs/`). The centring error is the distance of the detected object from the frame centre, as a fraction of the frame (0 = perfectly centred). FPS is the speed of the whole loop. The detection rate is lower for the whole section than for the demo clip because it includes the time when the object was being brought into view.

The full test log (16 test runs), the step-response measurements and plots are in **[docs/results](docs/results/README.md)**.

## Limitations and future work

- **Fast motion** blurs the image, so the detection drops for a few frames. A faster shutter or a higher frame rate camera would help.
- **Gear backlash** in the pan axis makes small corrections less precise.
- **Lighting**: strong backlighting and big lighting changes still need recalibration. Automatic white balance correction could reduce this.
- **Several objects at once**: mode 4 only aims at the midpoint of the objects it sees. It was only tried briefly in early tests; the demo selects one object at a time with keys 1-3.
