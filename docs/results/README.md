# Test results

Every run of `rig_tracker.py` writes a log (CSV), a summary and a plot to `rig_logs/`.
This page collects the runs used to develop and tune the system, in the order they were done.

**Columns**
- **Detection**: share of frames where the selected object was detected. Long runs include time with no object in view, so this is lower than the detection rate while an object is actually shown.
- **Median error**: distance from the object to the image centre, as a fraction of the frame (0 = perfectly centred).
- **Within 10%**: share of detected frames where the object was within 10% of the frame from the centre.

## Test runs

| Run | Setup | Length | FPS | Detection | Median error | Within 10% | What was tested / changed |
|---|---|---|---|---|---|---|---|
| 1 | Virtual rig, webcam | 14 s | 29 | 47% | 0.39 | 12% | First closed-loop test in simulation |
| 3 | Real rig, all three objects | 194 s | 24 | 30% | 0.22 | 15% | First long run on the real rig |
| 4 | Virtual rig, webcam | 11 s | 30 | 24% | 0.01 | 92% | Controller fixed in simulation |
| 5 | Virtual rig, webcam | 16 s | 31 | 26% | 0.01 | 86% | Repeat of run 4 |
| 7 | Real rig | 151 s | 23 | 32% | 0.30 | 0% | Rig ran to its end stops: the laptop camera was opened instead of the rig camera (see plot) |
| 10 | Real rig, rig camera selected automatically | 84 s | 27 | 20% | 0.19 | 23% | Rig camera instead of the laptop camera |
| 11 | Real rig, retuned controller | 543 s | 23 | 7% | **0.07** | **78%** | Gains and delays set from the measured step response |
| 12 | Real rig, all objects | 578 s | 25 | 31% | 0.12 | 39% | Long test with object switching |
| 13 | Real rig, all objects | 1738 s | 24 | 14% | 0.12 | 37% | 29-minute endurance test |
| 14 | Real rig | 292 s | 25 | 33% | 0.12 | 41% | Recording test (raw / overlay / mask videos) |
| 16 | Real rig | 164 s | 24 | 76% | 0.13 | 35% | Tighter ping pong colour range, solid masks |
| 17 | Real rig | 58 s | 24 | 67% | 0.12 | 36% | Repeat with the new detection |
| 18 | Real rig | 139 s | 24 | 44% | 0.10 | 48% | Sticky note and soccer ball checks |
| 19 | Real rig | 269 s | 17 | 31% | 0.19 | 19% | Run with heavy CPU load (low FPS) |
| 20 | Real rig, ping pong ball | 22 s | 23 | **97%** | **0.07** | **86%** | Short check before the final session |
| 21 | Real rig, all three objects | 663 s | 22 | 41% | 0.13 | 32% | Final demo session (recorded) |

Runs 2, 6, 8, 9 and 15 were short start-up checks (under 8 s) and are left out.

## Final session (run 21), per object

Measured while each object was selected:

| Object | Detected | Median centring error |
|---|---|---|
| Ping pong ball | 65% of frames (99% during the demo clip) | 0.14 of frame |
| Soccer ball | 84% of frames (93% during the demo clip) | 0.15 of frame |
| Pink sticky note | 90% of frames (97% during the demo clip) | 0.13 of frame |

Serial link: 100% of commands acknowledged, about 4 ms round trip.

## Rig step response (`tools/stepcal.py`)

| Quantity | Pan | Tilt |
|---|---|---|
| Image shift per command unit | ~1.9 (1.2-2.6, gear play) | ~1.6 |
| Dead time | 0.15-0.17 s | 0.15-0.17 s |
| 63% rise time | ~0.27 s | ~0.27 s |
| 90% rise time | 0.32-0.36 s | 0.32-0.36 s |

The first controller assumed a much shorter delay (0.06 s), which made the rig overshoot and oscillate.
Using the measured values (run 11) brought the median centring error from 0.21 to 0.07 of the frame.

## Plots

**Run 7: before tuning.** The commands drive both axes to their limit while the error stays exactly the same: the program had opened the laptop camera, so moving the rig never changed the image. This led to the automatic rig-camera selection used from run 10 on.

![Run 7](run07_real_rig_before_tuning.png)

**Run 11: after tuning from the step response.** The error stays close to zero while the object moves.

![Run 11](run11_after_controller_tuning.png)

**Run 21: final session.** Shaded by the selected object.

![Run 21](run21_final_session.png)
