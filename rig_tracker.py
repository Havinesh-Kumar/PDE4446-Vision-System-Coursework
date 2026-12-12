"""
rig_tracker.py - pan-tilt tracker: camera -> detection -> world Kalman -> PID -> rig.

Detection comes from two_ball_tracker.py (ping pong ball, soccer ball, sticky note).

  python rig_tracker.py                                     # real rig if plugged in, else virtual
  python rig_tracker.py --rig serial                        # real rig (port and camera found automatically)
  python rig_tracker.py --rig virtual                         # webcam + simulated pan-tilt
  python rig_tracker.py --rig virtual --source recordings/x.mp4   # replay a recording
  python rig_tracker.py --rig mock --source x.mp4 --no-ui     # batch replay: log + plots only

Rigs   serial  = Arduino with the fixed PanTiltSerial firmware
       virtual = digital pan-tilt (moving crop of the camera image) - full closed loop
       mock    = commands are only recorded and plotted (the image does not react)

Keys   1 ping pong   2 soccer   3 sticky note   4 all (rig aims at the midpoint of those seen)
       space  tracking on/off (rig holds still)      c  centre the rig
       x  flip pan direction    z  flip tilt direction  (then w to save)
       h  make the current rig position "home" (start / 'c' / lost-target position)
       k  Kalman + lead on/off (to show its effect)  v  raw detections on/off
       t  rig tuning sliders    y  detection sliders   w  save rig tuning to rig_config.json
       click an object = calibrate its colour (as in two_ball_tracker)   o  orange mask
       m  "Tracked mask" window on/off (on at start): grey = colour threshold, colour =
          the pixels of the object the rig is following
       r  start/stop recording the rig camera: recordings/rec_<time>_raw.mp4 (plain, for
          replay), _overlay.mp4 (as shown on screen) and _mask.mp4 (tracked mask)
       s  snapshot     q / Esc  quit

Every run writes rig_logs/<tag>_<time>.csv, a _summary.json (centring error, FPS,
detection rate, link quality) and a _plot.png of error and commands over time.
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)        # find the project modules even when started from elsewhere

_NEEDED = ("two_ball_tracker.py", "pantilt_control.py", "pantilt_link.py", "rig_telemetry.py")
_missing = [f for f in _NEEDED if not os.path.isfile(os.path.join(HERE, f))]
if _missing:
    raise SystemExit(
        f"Missing next to rig_tracker.py: {', '.join(_missing)}\n"
        f"  (looked in {HERE})\n"
        "All the project files must be in one folder. If you opened rig_tracker.py from inside\n"
        "the zip, Windows extracted only that one file: right-click the zip > Extract All,\n"
        "then open the extracted Ball_tracker FOLDER in VS Code (File > Open Folder).")

import cv2
import numpy as np

from pantilt_control import Pointing, RigParams
from pantilt_link import MockRig, SerialRig, VirtualRig
from rig_telemetry import RunLogger, StripChart
from two_ball_tracker import COLOURS, MODES, NAMES, TwoBallTracker, fit, open_source
WIN, RIG_WIN, MASK_WIN = "Pan-Tilt Tracker", "Rig tuning", "Tracked mask"

# slider name -> (RigParams field, slider units per field unit, slider max)
SLIDERS = {
    "Kp x10": ("kp", 10, 200), "Ki x100": ("ki", 100, 300), "Kd x100": ("kd", 100, 50),
    "Feed-fwd x100": ("ff_gain", 100, 150), "Deadband x1000": ("deadband", 1000, 150),
    "Max rate x100": ("max_rate", 100, 250), "Max accel x10": ("max_accel", 10, 200),
    "Lead ms": ("lead_s", 1000, 400), "Smooth ms": ("smooth_s", 1000, 400),
    "FF smooth ms": ("ff_smooth_s", 1000, 400), "Gate sigma": ("gate_sigma", 1, 15),
    "Cam delay ms": ("cam_delay_s", 1000, 300), "Servo tau ms": ("servo_tau", 1000, 300),
    "KF meas px": ("kf_meas_px", 1, 40), "KF accel /100": ("kf_accel_px", 0.01, 100),
}


def open_rig_sliders(p, skip):
    """Open the 'Rig tuning' window with one slider per controller setting (key 't')."""
    cv2.namedWindow(RIG_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(RIG_WIN, 430, 520)
    for name, (attr, k, mx) in SLIDERS.items():
        if attr not in skip:
            cv2.createTrackbar(name, RIG_WIN, int(round(getattr(p, attr) * k)), mx, lambda _v: None)


def read_rig_sliders(p, skip):
    """Copy the slider positions into the settings each frame (with a small floor so nothing is 0)."""
    for name, (attr, k, _mx) in SLIDERS.items():
        if attr in skip:
            continue
        v = cv2.getTrackbarPos(name, RIG_WIN)
        if v >= 0:
            floor = 1e-3 if attr in ("max_rate", "max_accel", "kf_meas_px", "kf_accel_px", "servo_tau") else 0.0
            setattr(p, attr, max(v / k, floor))


def tracked_mask_view(det, state, view, targets):
    """
    Binary mask of the object(s) being tracked, for the "Tracked mask" window.
      white      the pixels of each tracked object (solid: holes filled, stray bits removed)
      outline    object colour; bright = the rig is aiming at it this frame, dim = predicted
    The raw colour threshold (everything that passed the colour test, hand included) is a
    separate window: key o.
    """
    h, w = view.shape[:2]
    out = np.zeros((h, w, 3), np.uint8)
    aimed = {lab for lab in targets}
    th = max(1, round(w / 640))
    lines = []
    for label, m in det.masks(view).items():
        if label not in det.mode:
            continue
        st = state.get(label, {})
        out[m > 0] = (255, 255, 255)
        lit = label in aimed
        col = COLOURS[label] if lit else tuple(c // 2 for c in COLOURS[label])
        x, y, r = int(st["x"]), int(st["y"]), int(st["r"])
        cv2.circle(out, (x, y), int(r * 1.25) + 4, col, 2 * th if lit else th, cv2.LINE_AA)
        cv2.putText(out, NAMES[label], (x - r, max(y - int(r * 1.25) - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * th, col, th, cv2.LINE_AA)
        lines.append(f"{NAMES[label]}: {st.get('status', '?')}  {int((m > 0).sum())} px"
                     f"{'  <- rig aims here' if lit else ''}")
    if not lines:
        lines = [f"{' + '.join(NAMES[k] for k in det.mode)}: not tracked"]
    if len(targets) > 1:                         # several objects: the rig aims at the midpoint
        lines.append("rig aims at the midpoint")
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 24 * th, th)
    for i, txt in enumerate(lines):
        cv2.putText(out, txt, (10, 28 * th * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * th,
                    (255, 255, 255), th, cv2.LINE_AA)
    return out


def mode_name(mode):
    """Readable name of the selected object(s), e.g. 'ping pong ball'."""
    return " + ".join(NAMES[k] for k in mode)


def target_point(state, det, mode):
    """
    This frame's raw detection(s) of the selected object(s), in frame pixels. Only objects
    whose image track is CONFIRMED (3 hits in a row) and detected this frame count, so a
    single false detection never makes the rig jump.
    """
    pts = []
    for label in mode:
        ball = det.raw.get(label)
        if ball is not None and state.get(label, {}).get("status") == "DETECTED":
            pts.append((ball.x * det.scale, ball.y * det.scale, label))
    if not pts:
        return None, ()
    x = float(np.mean([p[0] for p in pts]))
    y = float(np.mean([p[1] for p in pts]))
    return (x, y), tuple(p[2] for p in pts)


def draw_rig_overlay(img, info, chart, link, p):
    """Draw the rig part of the overlay: deadband box, aim point, commands, link status and chart."""
    h, w = img.shape[:2]
    th = max(1, int(round(w / 640)))
    cx, cy = w // 2, h // 2
    # deadband box (errors inside it are left alone)
    dx, dy = int(p.deadband * w), int(p.deadband * h)
    cv2.rectangle(img, (cx - dx, cy - dy), (cx + dx, cy + dy), (120, 120, 120), th)
    if info["meas"] is not None and info["n_targets"] > 1:       # midpoint of both balls
        cv2.drawMarker(img, (int(info["meas"][0]), int(info["meas"][1])), (255, 255, 255),
                       cv2.MARKER_TILTED_CROSS, 18 * th, th)
    if info["est"] is not None:
        ex, ey = info["est"]
        cv2.circle(img, (int(ex), int(ey)), 5 * th, (0, 255, 0), -1, cv2.LINE_AA)
        if info["aim"] is not None:                              # Kalman lead (prediction)
            ax, ay = info["aim"]
            cv2.arrowedLine(img, (int(ex), int(ey)), (int(ax), int(ay)), (0, 255, 0), 2 * th,
                            cv2.LINE_AA, tipLength=0.3)

    sent = max(link["sent"], 1)
    lines = [
        f"RIG {link['mode']}   target status: {info['status']}",
        f"command  pan {info['pan']:+.3f}   tilt {info['tilt']:+.3f}",
        (f"error  {info['err_px'][0]:+5.0f},{info['err_px'][1]:+5.0f} px   "
         f"({info['err_norm']:.3f} of frame)") if info["err_px"] else "error  --",
        f"link OK {link['ok'] / sent * 100:5.1f}%  timeouts {link['timeouts']}  "
        f"rtt {link['rtt_ms']:.0f} ms" + ("" if link["connected"] else f"  DISCONNECTED {link['last_error']}"),
        f"tracking {'ON' if info['tracking'] else 'OFF (holding)'}   Kalman+lead "
        f"{'ON' if info['kalman'] else 'OFF'}   dir pan {'+' if p.kx > 0 else '-'} tilt "
        f"{'+' if p.ky > 0 else '-'} (x/z flip)" + ("   REC" if info["recording"] else ""),
    ]
    box_h = (20 * len(lines) + 10) * th
    y0 = h - box_h
    ov = img.copy()
    cv2.rectangle(ov, (0, y0), (min(w, 560 * th), h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
    for i, t in enumerate(lines):
        bad = ("DISCONNECTED" in t) or (i == 4 and "REC" in t)
        cv2.putText(img, t, (8 * th, y0 + (18 + 20 * i) * th), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * th, (0, 0, 255) if bad else (235, 235, 235), th, cv2.LINE_AA)
    ch = chart.render()
    if th > 1:
        ch = cv2.resize(ch, None, fx=th, fy=th, interpolation=cv2.INTER_NEAREST)
    chh, chw = ch.shape[:2]
    if chh < h and chw < w:
        img[h - chh:h, w - chw:w] = ch
    return img


def main():
    """Parse the options, open the camera and rig, then run the capture-detect-control-send loop."""
    ap = argparse.ArgumentParser(description="Pan-tilt tracker (ping pong ball, soccer, sticky note)")
    ap.add_argument("--source", default="rig",
                    help="rig (find the Logitech C270 automatically), webcam index or video file")
    ap.add_argument("--rig", default="auto", choices=["auto", "serial", "virtual", "mock"],
                    help="auto (default): the real rig if its Arduino is plugged in, else virtual")
    ap.add_argument("--port", default="auto", help="serial port (default: find the Arduino)")
    ap.add_argument("--mode", type=int, default=1, choices=[1, 2, 3, 4],
                    help="1 ping pong ball, 2 soccer, 3 sticky note, 4 all")
    ap.add_argument("--rate", type=float, default=30.0, help="commands per second (20-50)")
    ap.add_argument("--invert-pan", action="store_true", help="flip pan direction")
    ap.add_argument("--invert-tilt", action="store_true", help="flip tilt direction")
    ap.add_argument("--view", type=float, default=0.5, help="virtual rig: view size (fraction)")
    ap.add_argument("--no-kalman", action="store_true", help="start with Kalman+lead off")
    ap.add_argument("--no-ui", action="store_true", help="headless (batch replay)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--tag", default="run", help="log file name prefix")
    args = ap.parse_args()

    if args.rig == "auto":
        from serial.tools import list_ports
        from pantilt_link import ARDUINO_VIDS
        found = any(q.vid in ARDUINO_VIDS or "arduino" in (q.description or "").lower()
                    for q in list_ports.comports())
        args.rig = "serial" if found else "virtual"
        print("Pan-tilt rig " + ("found: using the real rig." if found else
              "(Arduino) not found: using the virtual rig on a webcam."))
    if args.source == "rig" and args.rig != "serial":
        args.source = "0"            # no real rig: any webcam will do

    p = RigParams.load()
    if args.invert_pan:
        p.kx = -p.kx
    if args.invert_tilt:
        p.ky = -p.ky

    if args.rig == "serial":
        print("Opening the rig (the board restarts: ~2 s) ...")
        rig = SerialRig(args.port, rate_hz=args.rate, start=(p.home_pan, p.home_tilt))
        print("Connected on", rig.port)
    elif args.rig == "virtual":
        rig = VirtualRig(rate_hz=args.rate, view_frac=args.view)
    else:
        rig = MockRig(rate_hz=args.rate)

    # The virtual rig has exactly known geometry and dynamics: use them (in memory only,
    # never written to rig_config.json, which holds the REAL rig's calibration).
    overrides = {}
    if isinstance(rig, VirtualRig):
        overrides = {"kx": rig.k[0], "ky": rig.k[1], "servo_tau": rig.tau,
                     "servo_speed": rig.max_speed, "cam_delay_s": rig.cmd_delay + rig.cam_delay,
                     "home_pan": 0.0, "home_tilt": 0.0}
    real_values = {k: getattr(p, k) for k in overrides}
    for k, v in overrides.items():
        setattr(p, k, v)

    mode = MODES[ord(str(args.mode))]
    det = TwoBallTracker(mode)
    point = Pointing(p)
    point.use_kalman = not args.no_kalman
    if not isinstance(rig, MockRig):
        rig.command(p.home_pan, p.home_tilt)       # go to home straight away (not 0 0)
    chart = StripChart()
    log = RunLogger(args.tag, meta={"rig": args.rig, "source": args.source,
                                    "mode": mode_name(mode)})

    cap = open_source(args.source, fallback=(args.rig != "serial"))   # real rig: its own camera only
    if not cap.isOpened():
        rig.close()
        raise SystemExit(f"Could not open source {args.source}")
    is_file = not (args.source.isdigit() or args.source == "rig")
    file_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)

    ui = not args.no_ui
    view_scale = {"s": 1.0}
    if ui:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WIN, lambda ev, mx, my, fl, pr: det.calibrate(
            mx / view_scale["s"], my / view_scale["s"]) if ev == cv2.EVENT_LBUTTONDOWN else None)
        print(__doc__.split("Every run")[0])

    sliders = det_sliders = show_raw_colour = False
    show_mask = True                # "Tracked mask" window (key m)
    writer, prev_t, fps, frame_i = None, time.perf_counter(), 0.0, 0
    rec = {}                        # key r: 'overlay' and 'mask' video writers (raw = writer)
    last_targets = ()
    sim_t = 0.0                     # stream time: sum of dt (= video time when replaying)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now = time.perf_counter()
            real_dt, prev_t = now - prev_t, now
            if frame_i > 1:
                fps = 0.9 * fps + 0.1 / max(real_dt, 1e-6) if fps else 1 / max(real_dt, 1e-6)
            dt = file_dt if is_file else min(max(real_dt, 1e-3), 0.2)
            if writer is not None:
                writer.write(frame)
            if ui and sliders:
                read_rig_sliders(p, overrides)
            if ui and det_sliders:
                det.read_tuning()

            # 1. what the camera sees (virtual rig: a window that moves with its servos)
            view = rig.apply(frame, dt) if isinstance(rig, VirtualRig) else frame
            h, w = view.shape[:2]
            # 2. detect + track in the image
            state = det.process(view, dt)
            meas, targets = target_point(state, det, det.mode)
            if targets != last_targets and len(targets) and len(last_targets):
                point.reset_target()        # target changed (e.g. midpoint -> one ball)
            last_targets = targets
            # 3. world Kalman + controller -> command; 4. send (link rate-limits + waits OK)
            out = point.step(meas, (w, h), dt)
            sim_t += dt
            if isinstance(rig, MockRig):
                # stream time (not wall-clock), so a fast replay is rate-limited like live
                rig.command(out["pan"], out["tilt"], sim_t)
            else:
                rig.command(out["pan"], out["tilt"])

            # 5. log: centring error from the raw detection (not the filtered estimate)
            err_px = (meas[0] - w / 2, meas[1] - h / 2) if meas else None
            err_norm = float(np.hypot(err_px[0] / w, err_px[1] / h)) if meas else None
            link = rig.stats()
            log.log(dt=dt, fps=fps, mode=mode_name(det.mode), status=out["status"],
                    meas_x=meas[0] if meas else None, meas_y=meas[1] if meas else None,
                    err_x_px=err_px[0] if err_px else None, err_y_px=err_px[1] if err_px else None,
                    err_norm=err_norm, pan=out["pan"], tilt=out["tilt"],
                    kalman=int(point.use_kalman), tracking=int(point.ctrl.enabled),
                    link_sent=link["sent"], link_ok=link["ok"], link_timeouts=link["timeouts"])
            chart.add(out["pan"], out["tilt"], err_norm)

            if args.max_frames and frame_i >= args.max_frames:
                break
            if not ui:
                continue

            # 6. display
            img = det.draw(view, fps)
            info = {"meas": meas, "n_targets": len(targets), "est": out["est_px"],
                    "aim": out["aim_px"], "status": out["status"], "pan": out["pan"],
                    "tilt": out["tilt"], "err_px": err_px, "err_norm": err_norm or 0.0,
                    "tracking": point.ctrl.enabled, "kalman": point.use_kalman,
                    "recording": writer is not None}
            img = draw_rig_overlay(img, info, chart, link, p)
            if isinstance(rig, VirtualRig):
                mini = rig.minimap(frame)
                mh, mw = mini.shape[:2]
                if mh + 130 < img.shape[0] and mw < img.shape[1]:
                    img[img.shape[0] - 130 - mh:img.shape[0] - 130, img.shape[1] - mw:] = mini
            shown = fit(img)
            view_scale["s"] = shown.shape[1] / img.shape[1]
            cv2.imshow(WIN, shown)
            if writer is not None:      # recording: what the rig camera sees, as shown on screen
                mask_img = tracked_mask_view(det, state, view, targets)
                for name, picture in (("overlay", img), ("mask", mask_img)):
                    if name not in rec:
                        ph, pw = picture.shape[:2]
                        rec[name] = cv2.VideoWriter(rec_base + f"_{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                                    max(fps, 15.0), (pw, ph))
                    rec[name].write(picture)
            if show_raw_colour:
                cv2.imshow("Orange threshold", fit(det.pingpong.mask, 480, 360))
            if show_mask:
                cv2.imshow(MASK_WIN, fit(tracked_mask_view(det, state, view, targets), 480, 360))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in MODES:
                det.set_mode(MODES[key])
                point.reset_target()
                print("Mode", mode_name(det.mode))
            elif key == ord(" "):
                point.ctrl.enabled = not point.ctrl.enabled
            elif key in (ord("x"), ord("z")):
                # The rig runs AWAY from the ball on an axis = that axis' sign is wrong.
                attr = "kx" if key == ord("x") else "ky"
                setattr(p, attr, -getattr(p, attr))
                if attr in real_values:                   # virtual rig: keep the real value too
                    real_values[attr] = -real_values[attr]
                point.reset_target()
                print(f"{'Pan' if attr == 'kx' else 'Tilt'} direction flipped: {attr} = {getattr(p, attr):+.3f}"
                      "  (press w to save)")
            elif key == ord("c"):
                point.centre()
            elif key == ord("h"):
                p.home_pan, p.home_tilt = float(point.ctrl.cmd[0]), float(point.ctrl.cmd[1])
                print(f"Home set to pan {p.home_pan:+.2f} tilt {p.home_tilt:+.2f}  (press w to save)")
            elif key == ord("k"):
                point.use_kalman = not point.use_kalman
                point.reset_target()
            elif key == ord("v"):
                det.show_raw = not det.show_raw
            elif key == ord("m"):
                show_mask = not show_mask
                if not show_mask:
                    cv2.destroyWindow(MASK_WIN)
            elif key == ord("o"):
                show_raw_colour = not show_raw_colour
                if not show_raw_colour:
                    cv2.destroyWindow("Orange threshold")
            elif key == ord("t"):
                sliders = not sliders
                if sliders:
                    open_rig_sliders(p, overrides)
                else:
                    cv2.destroyWindow(RIG_WIN)
            elif key == ord("y"):
                det_sliders = not det_sliders
                if det_sliders:
                    det.open_tuning()
                else:
                    cv2.destroyWindow("Tuning")
            elif key == ord("w"):
                tuned = {k: getattr(p, k) for k in overrides}
                for k, v in real_values.items():          # never save virtual geometry
                    setattr(p, k, v)
                p.save()
                for k, v in tuned.items():
                    setattr(p, k, v)
                print("Saved rig_config.json")
            elif key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(os.path.join(HERE, f"rigsnap_{stamp}_raw.png"), frame)
                cv2.imwrite(os.path.join(HERE, f"rigsnap_{stamp}_overlay.png"), img)
                print("Saved snapshot", stamp)
            elif key == ord("r"):
                if writer is None:
                    os.makedirs(os.path.join(HERE, "recordings"), exist_ok=True)
                    rec_base = os.path.join(HERE, "recordings", f"rec_{time.strftime('%Y%m%d_%H%M%S')}")
                    fh, fw = frame.shape[:2]
                    writer = cv2.VideoWriter(rec_base + "_raw.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                                             max(fps, 15.0), (fw, fh))
                    print("Recording from the rig camera ->", rec_base + "_raw / _overlay / _mask.mp4")
                else:
                    writer.release()
                    writer = None
                    for v in rec.values():
                        v.release()
                    rec.clear()
                    print("Recording stopped:", rec_base + "_*.mp4")
    finally:
        if writer is not None:
            writer.release()
        for v in rec.values():
            v.release()
        cap.release()
        link = rig.stats()
        if isinstance(rig, MockRig):
            rig.plot(log.base + "_commands.png")
        rig.close()
        cv2.destroyAllWindows()
        summary = log.close(link)
        print("\nRun summary ->", log.base + "_summary.json")
        for k, v in summary.items():
            print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()
