"""
stepcal.py - measure the real rig's step response from its own camera.

The rig is stepped by a small amount on each axis while the camera watches. Phase
correlation between frames gives how far the image moved, so this measures:
  * image shift per command unit (the kx / ky values in rig_config.json)
  * dead time and rise time (cam_delay_s and servo_tau)

  python tools/stepcal.py              # rig camera found automatically
  python tools/stepcal.py --camera 1   # or a camera index
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from pantilt_link import SerialRig
from two_ball_tracker import find_rig_camera

STEP = 0.15          # command units
HOME = (0.0, -0.3)


def main():
    """Step each axis of the rig and measure image shift, dead time and rise time from the camera."""
    ap = argparse.ArgumentParser(description="Rig step-response test")
    ap.add_argument("--camera", default="rig", help="'rig' (find the C270) or a camera index")
    ap.add_argument("--port", default="auto")
    args = ap.parse_args()

    if args.camera == "rig":
        cap = find_rig_camera()
        if cap is None:
            raise SystemExit("Rig camera not found")
    else:
        cap = cv2.VideoCapture(int(args.camera), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    rig = SerialRig(args.port, rate_hz=30, start=HOME)

    def gray():
        """Next camera frame as a float32 grey image (for phase correlation)."""
        ok, f = cap.read()
        if not ok:
            raise SystemExit("Camera stopped")
        return np.float32(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))

    w, h = gray().shape[::-1]
    rig.command(*HOME)
    t0 = time.time()
    while time.time() - t0 < 2.5:            # let the rig settle
        gray()

    results = {}
    for axis, i in (("pan", 0), ("tilt", 1)):
        gains, times = [], []
        for sign in (1, -1, 1, -1):
            rig.command(*HOME)
            t0 = time.time()
            while time.time() - t0 < 1.2:
                ref = gray()
            step = [0.0, 0.0]
            step[i] = sign * STEP
            rig.command(HOME[0] + step[0], HOME[1] + step[1])
            ts, trace = time.time(), []
            while time.time() - ts < 1.5:
                (sx, sy), _ = cv2.phaseCorrelate(ref, gray())
                trace.append((time.time() - ts, (sx / w, sy / h)[i]))
            tr = np.array(trace)
            final = tr[-5:, 1].mean()
            frac = tr[:, 1] / final if abs(final) > 1e-3 else np.zeros(len(tr))
            t10, t63, t90 = (tr[np.argmax(frac > f), 0] for f in (0.1, 0.63, 0.9))
            gains.append(final / step[i])
            times.append((t10, t63, t90))
            print(f"{axis} step {step[i]:+.2f}: shift {final:+.3f} of frame -> k {final / step[i]:+.2f}   "
                  f"t10 {t10:.2f}s  t63 {t63:.2f}s  t90 {t90:.2f}s", flush=True)
        t10, t63, t90 = np.median(np.array(times), 0)
        results[axis] = {"k": round(float(np.median(gains)), 2), "dead_time_s": round(float(t10), 2),
                         "t63_s": round(float(t63), 2), "t90_s": round(float(t90), 2)}

    rig.command(*HOME)
    time.sleep(0.5)
    rig.close()
    cap.release()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
