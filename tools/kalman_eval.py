"""
kalman_eval.py - show the effect of the image Kalman filter on a recorded rig video.

The recording is replayed through the same detector and Kalman tracker that the live
tracker uses (two_ball_tracker.TwoBallTracker). For every frame it records the RAW
detection and the KALMAN estimate of the selected object, then reports:

  * frames with a raw detection vs frames with a position (raw + bridged by prediction)
  * jitter: RMS of the frame-to-frame change in velocity (2nd difference, px), raw vs Kalman,
    over stretches where the object was detected in consecutive frames
  * a plot of the x position: raw detections (dots) and the Kalman estimate (line)

No rig or camera is needed.

  python tools/kalman_eval.py recordings/rec_..._raw.mp4 --object pingpong
  python tools/kalman_eval.py clip.mp4 --object note --start 2970 --frames 1500 --plot note_kf.png
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from two_ball_tracker import MODES, TwoBallTracker  # noqa: E402

OBJECTS = {"pingpong": "1", "soccer": "2", "note": "3"}   # object name -> mode key


def jitter(xy):
    """RMS second difference (px) over consecutive valid samples; NaN rows break the runs."""
    d2 = xy[2:] - 2 * xy[1:-1] + xy[:-2]                 # NaN wherever a sample is missing
    d2 = d2[np.all(np.isfinite(d2), axis=1)]
    return float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1)))) if len(d2) else float("nan")


def main():
    ap = argparse.ArgumentParser(description="Raw detection vs Kalman estimate on a recording")
    ap.add_argument("video")
    ap.add_argument("--object", choices=OBJECTS, default="pingpong")
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--frames", type=int, default=0, help="number of frames (0 = to the end)")
    ap.add_argument("--fps", type=float, default=24.8, help="frame rate the video was recorded at")
    ap.add_argument("--plot", default="", help="save a PNG of x position, raw vs Kalman")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    det = TwoBallTracker(MODES[ord(OBJECTS[args.object])])
    dt = 1.0 / args.fps

    raw, kal = [], []                                   # (x, y) per frame, NaN = nothing
    while not args.frames or len(raw) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        state = det.process(frame, dt)
        ball = det.raw.get(args.object)
        st = state.get(args.object, {})
        raw.append((ball.x * det.scale, ball.y * det.scale) if ball is not None else (np.nan, np.nan))
        kal.append((st["x"], st["y"]) if "x" in st else (np.nan, np.nan))
    raw, kal = np.array(raw, float), np.array(kal, float)

    n = len(raw)
    has_raw = np.isfinite(raw[:, 0])
    has_kal = np.isfinite(kal[:, 0])
    both = has_raw & has_kal
    # jitter compared on the SAME frames: those where both have a position
    raw_j = jitter(np.where(both[:, None], raw, np.nan))
    kal_j = jitter(np.where(both[:, None], kal, np.nan))
    print(f"{args.object}: {n} frames ({n / args.fps:.1f} s)")
    print(f"  raw detection          {100 * has_raw.mean():5.1f} % of frames")
    print(f"  Kalman position        {100 * has_kal.mean():5.1f} % of frames "
          f"({int((has_kal & ~has_raw).sum())} missed frames bridged by prediction)")
    print(f"  jitter (RMS 2nd diff)  raw {raw_j:.2f} px   Kalman {kal_j:.2f} px   "
          f"({100 * (1 - kal_j / raw_j):.0f} % less)")
    if both.any():
        gap = np.hypot(*(kal[both] - raw[both]).T)
        print(f"  Kalman - raw distance  median {np.median(gap):.1f} px")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = np.arange(n) / args.fps
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(t, raw[:, 0], ".", ms=3, color="0.55", label="raw detection")
        ax.plot(t, kal[:, 0], "-", lw=1.2, color="tab:orange", label="Kalman estimate")
        bridged = has_kal & ~has_raw
        ax.plot(t[bridged], kal[bridged, 0], "o", ms=3, mfc="none", color="tab:red",
                label="bridged by prediction")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("x position (px)")
        ax.set_title(f"{args.object}: raw detection vs Kalman estimate "
                     f"(jitter {raw_j:.1f} -> {kal_j:.1f} px)")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print("  plot:", args.plot)


if __name__ == "__main__":
    main()
