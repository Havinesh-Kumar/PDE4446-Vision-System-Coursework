"""
replay_eval.py - run a detector on a recorded rig video and report how often it finds the object.

Used to test detector changes offline on the same footage, without the rig.

  python tools/replay_eval.py recordings/rec_..._raw.mp4 --object pingpong
  python tools/replay_eval.py clip.mp4 --object note --every 5 --sheet note_sheet.jpg
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from two_ball_tracker import NAMES, TwoBallTracker

TILE_W = 320


def main():
    """Replay the video through one detector and print the raw detection and tracking rates."""
    ap = argparse.ArgumentParser(description="Offline detector test on a recording")
    ap.add_argument("video")
    ap.add_argument("--object", default="pingpong", choices=list(NAMES))
    ap.add_argument("--every", type=int, default=1, help="test every Nth frame")
    ap.add_argument("--sheet", help="save a contact sheet of tested frames (jpg)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    det = TwoBallTracker((args.object,))
    tested = found = tracked = 0
    tiles = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        state = det.process(frame, 1.0 / fps)       # every frame, so the Kalman track works
        if i % args.every == 0:
            tested += 1
            found += det.raw.get(args.object) is not None
            st = state.get(args.object, {})
            tracked += "x" in st
            if args.sheet and len(tiles) < 48:
                vis = det.draw(frame)
                tiles.append(cv2.resize(vis, (TILE_W, int(TILE_W * vis.shape[0] / vis.shape[1]))))
        i += 1

    name = NAMES[args.object]
    print(f"{name}: {tested} frames tested")
    print(f"  detected in   {found / max(tested, 1):6.1%} of frames (raw detection)")
    print(f"  tracked in    {tracked / max(tested, 1):6.1%} of frames (Kalman track shown)")
    if args.sheet and tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)])
        cv2.imwrite(args.sheet, sheet)
        print("  contact sheet ->", args.sheet)


if __name__ == "__main__":
    main()
