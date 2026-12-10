"""
two_ball_tracker.py - classical OpenCV detector + Kalman tracker for three objects.

  Object 1 = orange ping pong ball
  Object 2 = mini soccer ball (black/white panels)
  Object 3 = pink square sticky note (non-spherical object)

Only OpenCV and NumPy are needed (Ultralytics only with --yolo).

First run: calibrate on your camera
  Hold an object in view and LEFT-CLICK on it. The tracker measures it as your camera
  sees it and sets that object's thresholds. Do it once per object, then press w to save
  them to ball_settings.json. In modes 1/2/3 the click calibrates that object; in mode 4
  it calibrates the object under the cursor (orange = ping pong, pink = sticky note).

Keys
  1 / 2 / 3   track ping pong / soccer / sticky note
  4           track all three                      click   calibrate (see above)
  d           debug: rejected candidates + reason  t       tuning sliders
  m           mask windows                         v       raw detection vs Kalman circle
  s           snapshot (raw, annotated, mask)      r       start / stop recording
  w           save settings                        q, Esc  quit

Usage
  python two_ball_tracker.py                           # webcam 0
  python two_ball_tracker.py --source 1                # another webcam
  python two_ball_tracker.py --source clip.mp4         # recorded video (replay test)
  python two_ball_tracker.py --source photo.jpg --save out   # one image -> out_*.png
  python two_ball_tracker.py --yolo                    # add YOLO12 "sports ball" fallback

Pipeline (each frame, on a copy scaled to 640 px wide)
  Ping pong  HSV threshold (+ the over-exposed side) -> opening/closing -> contours ->
             circle (robust RANSAC refit if a finger breaks it) -> checks: fill,
             circularity, no orange around it, strongly saturated, crisp round edge
  Soccer     candidate circles (Hough outline, round neutral-colour blobs; if none pass,
             clusters of dark pentagon-like panels) -> checks on the disc's own pixels:
             light/dark contrast, neutral white, dark share, convex panels -> snap to the
             ball's real edge and check again
  Note       HSV threshold for pink -> opening/closing -> contours -> rotated rectangle ->
             checks: the blob fills its rectangle, near-square sides, convex, ~4 corners
  Tracking   the detection nearest the prediction -> constant-velocity Kalman filter
             (shown after 3 hits in a row, coasts through short misses)

Why these methods (and not the others from the module list)
  * HSV + morphology + contours: the fastest, most reliable cue for a one-colour object;
    shape analysis (circle vs. rectangle) then tells a ball from a sticky note.
  * The soccer ball is white/black like walls, shirts and hair, so colour alone fails;
    its round outline and pentagon panels are what make it unique.
  * ORB: a small, repetitive, low-texture ball gives few distinctive keypoints.
  * Haar cascades: need thousands of labelled images and only give boxes, no mask.
  * YOLO12 (COCO): one "sports ball" class for both balls and ~40-80 ms/frame on a CPU,
    so it is only an optional fallback here (--yolo).
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "ball_settings.json")
PROC_WIDTH = 640                     # detection runs on a copy this wide (speed)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

NAMES = {"pingpong": "ping pong", "soccer": "soccer", "note": "sticky note"}
COLOURS = {"pingpong": (0, 140, 255), "soccer": (255, 200, 0), "note": (180, 60, 255)}  # BGR
MODES = {ord("1"): ("pingpong",), ord("2"): ("soccer",), ord("3"): ("note",),
         ord("4"): ("pingpong", "soccer", "note")}


# =========================================================================== #
#  Settings: everything you may need to tune, in one place
# =========================================================================== #
@dataclass
class Settings:
    # --- ping pong colour (OpenCV hue 0-179); clicking the ball sets these ---
    # Measured on the rig camera (HSV tuner, 2026-12-09): the ball shows up very bright
    # but washed out, so brightness is the main cue and saturation is only moderate.
    hue_lo: int = 0               # if hue_lo > hue_hi the range wraps through red
    hue_hi: int = 30              # orange is ~5-25; 114 also let in yellow/green/cyan
    sat_min: int = 65
    val_min: int = 160            # 221 lost the ball once it left the brightest light
    hot_hue_extra: int = 8        # the over-exposed side of the ball turns yellowish
    min_fill: float = 0.60        # orange share of the fitted circle
    # --- soccer ball; clicking the ball sets these ---
    min_contrast: int = 70        # grey-level gap between white and black panels
    white_sat: int = 45           # white panels must be less saturated than this
    min_edge: float = 0.40        # share of the ball's outline found as edges
    hough_quality: float = 0.70   # HOUGH_GRADIENT_ALT 'perfectness': lower = more circles
    # --- sticky note colour (pink is hue ~167 of 179); clicking the note sets these ---
    note_hue_lo: int = 150
    note_hue_hi: int = 174         # skin and lips sit at ~175-179: kept out
    note_sat_min: int = 50        # pink paper is only moderately saturated
    note_val_min: int = 60
    note_min_fill: float = 0.80   # blob area / its rotated rectangle (a square fills it)
    # --- Kalman filter ---
    kalman_noise_px: int = 6      # expected detection jitter (px at 640 wide)
    kalman_accel: int = 20        # x100 px/s^2: how quickly the ball may change speed

    @classmethod
    def load(cls):
        s = cls()
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE) as f:
                for key, value in json.load(f).items():
                    if not hasattr(s, key):
                        continue                      # settings from an older version
                    if isinstance(getattr(s, key), float) and value > 1:
                        value = value / 100           # older files stored fractions in %
                    setattr(s, key, type(getattr(s, key))(value))
        return s

    def save(self):
        with open(SETTINGS_FILE, "w") as f:
            json.dump(asdict(self), f, indent=2)


# slider ranges; fractions are shown in percent
SLIDERS = {"hue_lo": 179, "hue_hi": 179, "sat_min": 255, "val_min": 255, "hot_hue_extra": 20,
           "min_fill": 100, "min_contrast": 200, "white_sat": 255, "min_edge": 100,
           "hough_quality": 100, "note_hue_lo": 179, "note_hue_hi": 179, "note_sat_min": 255,
           "note_val_min": 255, "note_min_fill": 100, "kalman_noise_px": 30, "kalman_accel": 100}


# =========================================================================== #
#  Shared helpers
# =========================================================================== #
@dataclass
class Ball:
    """One detection, in processing pixels."""
    label: str
    x: float
    y: float
    r: float
    score: float
    source: str = ""          # soccer only: which proposal found it
    box: tuple = None         # sticky note only: (width, height, angle) of its rectangle


def disc_mask(shape, x, y, r):
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(round(x)), int(round(y))), max(int(round(r)), 1), 255, -1)
    return m


def ellipse_kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def keep_best(balls, rank=lambda b: b.score):
    """Non-maximum suppression: drop a ball whose centre lies inside a better one."""
    kept = []
    for b in sorted(balls, key=rank, reverse=True):
        if all(np.hypot(b.x - k.x, b.y - k.y) > 0.8 * max(b.r, k.r) for k in kept):
            kept.append(b)
    return kept


def ransac_circle(pts, r_lo, r_hi, iters=80):
    """
    The circle through the most outline points. Points on a finger or a highlight 'bite'
    are outliers, so (unlike a least-squares fit) they don't pull the circle.
    Returns (x, y, r, share of points on the circle) or None.
    """
    if len(pts) < 12:
        return None
    pts = pts.astype(np.float64)
    rng = np.random.default_rng(0)                # fixed seed: same frame -> same answer
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-6:
            continue                              # the 3 points are on a line
        sa, sb, sc = a @ a, b @ b, c @ c
        cx = (sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d
        cy = (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d
        r = np.hypot(a[0] - cx, a[1] - cy)
        if not r_lo <= r <= r_hi:
            continue
        n = int((np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < max(1.5, 0.05 * r)).sum())
        if n > best_n:
            best, best_n = (cx, cy, r), n
    return None if best is None else (*best, best_n / len(pts))


def outline_support(img, x, y, r, lo=0.7, hi=1.35):
    """
    Look for a circle outline near (x, y, r): for a small grid of centres, histogram the
    distance to every Canny edge pixel - a circle makes a sharp peak. Returns the refined
    (x, y, r) and the share of the circumference found as edges (0..1).
    """
    h, w = img.shape
    R = int(hi * r) + 3
    x0, y0, x1, y1 = max(int(x) - R, 0), max(int(y) - R, 0), min(int(x) + R, w), min(int(y) + R, h)
    edges = cv2.Canny(cv2.GaussianBlur(img[y0:y1, x0:x1], (5, 5), 1.2), 40, 120)
    ys, xs = np.nonzero(edges)
    if len(xs) < 20:
        return x, y, r, 0.0
    xs, ys = xs + x0, ys + y0
    bins = max(int((hi - lo) * r), 4)
    step = max(0.05 * r, 1.0)
    best = (0.0, x, y, r)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            cx, cy = x + dx * step, y + dy * step
            hist, edges_r = np.histogram(np.hypot(xs - cx, ys - cy), bins=bins, range=(lo * r, hi * r))
            hist = np.convolve(hist, [1, 1, 1], "same")
            i = int(hist.argmax())
            rr = 0.5 * (edges_r[i] + edges_r[i + 1])
            share = hist[i] / (2 * np.pi * rr)
            if share > best[0]:
                best = (share, cx, cy, rr)
    share, cx, cy, rr = best
    return cx, cy, rr, min(share, 1.0)


# =========================================================================== #
#  Object 1: ping pong ball  (colour segmentation + shape checks)
# =========================================================================== #
class PingPongDetector:
    """
    Colour mask -> blobs -> a circle per blob -> checks. A clean round blob is accepted on
    its circularity and fill straight away; a blob broken by a finger or a highlight gets
    a robust (RANSAC) circle first. Extra checks keep skin, wood and orange clothing out.
    """
    MIN_RADIUS = 3            # px; smaller blobs are noise
    HOT_VAL_MIN = 200         # 'over-exposed' = at least this bright
    SHADE = 0.65              # shaded pixels down to this x val_min count if they touch the ball
    ROUND = 0.8               # fill and circularity both above this = a clean round blob
    MAX_SPILL = 0.4           # max orange share in the ring just outside the ball
    SAT_MARGIN = 20           # the ball is at least this much above sat_min (skin isn't) ...
    BRIGHT = 200              # ... unless it is this bright (a washed-out ball under lights)
    MIN_EDGE = 0.2            # share of the outline seen as an edge in the saturation image
    SPLIT_MIN_GAP = 40        # saturation gap (ball vs. hand) needed to split a merged blob

    def __init__(self, settings):
        self.S = settings
        self.mask = None      # last orange mask (the soccer detector uses it too)
        self.rejected = []    # (x, y, r, reason) for the debug view

    def make_mask(self, hsv):
        """
        Orange pixels, plus the over-exposed (yellowish, very bright) side and the shaded
        (darker) underside of the ball - but only where they touch real orange, so a
        separate yellow or dim orange object never counts on its own.
        """
        S = self.S
        hot_hi = min(S.hue_hi + S.hot_hue_extra, 179)
        if S.hue_lo <= S.hue_hi:
            strong = cv2.inRange(hsv, (S.hue_lo, S.sat_min, S.val_min), (S.hue_hi, 255, 255))
        else:                 # range wraps round the end of the hue circle (reds)
            strong = cv2.inRange(hsv, (S.hue_lo, S.sat_min, S.val_min), (179, 255, 255)) | \
                     cv2.inRange(hsv, (0, S.sat_min, S.val_min), (S.hue_hi, 255, 255))
        hot = cv2.inRange(hsv, (min(S.hue_lo, S.hue_hi), S.sat_min, self.HOT_VAL_MIN), (hot_hi, 255, 255))
        # the shaded underside of a ball lit from above: same colour, less bright
        shade = cv2.inRange(hsv, (min(S.hue_lo, S.hue_hi), S.sat_min, int(self.SHADE * S.val_min)),
                            (S.hue_hi if S.hue_lo <= S.hue_hi else 179, 255, 255))
        both = strong | hot | shade
        n, labels = cv2.connectedComponents(both)
        if n > 1:
            keep = np.unique(labels[strong > 0])
            both = (np.isin(labels, keep[keep > 0]) * 255).astype(np.uint8)
        k = ellipse_kernel(5)
        m = cv2.morphologyEx(both, cv2.MORPH_OPEN, k)                 # delete speckle noise
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)  # fill highlight holes

    def detect(self, hsv):
        self.mask = self.make_mask(hsv)
        self.rejected = []
        balls = []
        for c in cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            result = self._check(c, hsv, self.mask)
            if result is None or isinstance(result, Ball):
                balls += [result] if result else []
                continue
            # failed: maybe the ball merged with the hand holding it - try its saturated core
            cores = [self._check(cc, hsv, core) for cc, core in self._saturated_cores(c, hsv)]
            cores = [b for b in cores if isinstance(b, Ball)]
            balls += cores
            if not cores:
                self.rejected.append(result)
        return sorted(balls, key=lambda b: (b.score, b.r), reverse=True)

    def _saturated_cores(self, contour, hsv):
        """
        Under warm light, skin (and wood) turns orange enough to pass the colour test, so a
        ball held in the fingers merges with the hand into one blob. The ball is much more
        saturated (~200+) than skin (~60-130): split the blob's saturation with Otsu and
        return the strongly saturated part(s) as (contour, mask) pairs.
        """
        region = np.zeros_like(self.mask)
        cv2.drawContours(region, [contour], -1, 255, -1)
        sat = hsv[..., 1]
        values = sat[region > 0]
        if len(values) < 50:
            return []
        t, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high, low = values[values > t], values[values <= t]
        if len(high) == 0 or len(low) == 0 or high.mean() - low.mean() < self.SPLIT_MIN_GAP:
            return []                             # one uniform colour: nothing to split
        core = ((region > 0) & (sat > t)).astype(np.uint8) * 255
        k = ellipse_kernel(5)
        core = cv2.morphologyEx(cv2.morphologyEx(core, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        return [(cc, core) for cc in cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]]

    def _check(self, contour, hsv, mask):
        """One blob of `mask` -> a Ball, (x, y, r, reason) if it is not the ball, or None (noise)."""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < np.pi * self.MIN_RADIUS ** 2 or perimeter == 0:
            return None
        circularity = min(4 * np.pi * area / perimeter ** 2, 1.0)   # 1.0 = perfect circle
        region = np.zeros_like(mask)
        cv2.drawContours(region, [contour], -1, 255, -1)

        def fill(x, y, r):                       # share of the circle covered by the blob
            d = disc_mask(region.shape, x, y, r)
            return (region[d > 0] > 0).mean() if d.any() else 0.0

        (x, y), r = cv2.minEnclosingCircle(contour)
        f = fill(x, y, r)
        if f < self.ROUND or circularity < self.ROUND:   # broken outline: robust refit
            rc = ransac_circle(contour.reshape(-1, 2), 0.4 * r, 1.2 * r)
            if rc is not None and rc[3] > 0.35 and fill(*rc[:3]) > f:
                x, y, r = rc[:3]
                f = fill(x, y, r)
        if f < self.S.min_fill:
            return x, y, r, f"fill {f:.2f}"

        ring = cv2.subtract(disc_mask(region.shape, x, y, max(1.3 * r, r + 6)),
                            disc_mask(region.shape, x, y, max(1.12 * r, r + 3)))
        spill = (mask[ring > 0] > 0).mean() if ring.any() else 1.0
        if spill > self.MAX_SPILL:               # orange sleeve, wall, box...
            return x, y, r, f"spill {spill:.2f}"

        # skin and wood are only just orange AND dim; a washed-out ball is still very bright
        sat = float(np.median(hsv[..., 1][region > 0]))
        val = float(np.median(hsv[..., 2][region > 0]))
        if sat < self.S.sat_min + self.SAT_MARGIN and val < self.BRIGHT:
            return x, y, r, f"dull {sat:.0f}"

        edge = outline_support(hsv[..., 1], x, y, r, lo=0.8, hi=1.25)[3]
        if edge < self.MIN_EDGE:
            return x, y, r, f"edge {edge:.2f}"

        score = 0.35 * f + 0.25 * circularity + 0.2 * (1 - spill) + 0.2 * edge
        return Ball("pingpong", x, y, r, score)

    def calibrate(self, hsv, x, y):
        """Learn the ball's colour from a 15x15 patch around the click."""
        p = hsv[max(int(y) - 7, 0):int(y) + 8, max(int(x) - 7, 0):int(x) + 8].reshape(-1, 3)
        hue = float(np.median(p[:, 0]))
        S = self.S
        S.hue_lo, S.hue_hi = int(max(hue - 9, 0)), int(min(hue + 9, 179))
        S.sat_min = int(np.clip(0.6 * np.percentile(p[:, 1], 10), 50, 200))
        S.val_min = int(np.clip(0.5 * np.percentile(p[:, 2], 10), 40, 200))
        print(f"Ping pong calibrated: hue {S.hue_lo}-{S.hue_hi}, sat >= {S.sat_min}, "
              f"val >= {S.val_min}   (press w to save)")


# =========================================================================== #
#  Object 2: soccer ball  (circle proposals + panel verification)
# =========================================================================== #
class SoccerDetector:
    """
    1. Proposals:
         outline  - HOUGH_GRADIENT_ALT circles (fast, few candidates in a cluttered room)
         body     - round blobs of unsaturated (white/grey/black) pixels
         panels   - only if nothing passed: clusters of small pentagon-like dark blobs,
                    with a classic Hough search in a small window around each cluster
                    (a white ball on a white wall has almost no outline)
    2. Each proposal is judged on its OWN pixels: Otsu splits the disc into light and dark,
       so it works whether the white panels look 230 or 140 on this camera. A face, hair
       or a shirt fails the panel-shape test: real pentagons are convex (solidity ~0.91-
       0.96), dark regions inside false circles are ragged (~0.4-0.85).
    3. The best passing circle is snapped to the ball's real edge and checked once more.
    """
    MIN_RADIUS = 7            # px
    MAX_RADIUS = 0.45         # x the shorter image side
    INNER = 0.88              # judge inside this share of the radius (no background)
    MIN_IN_FRAME = 0.7        # share of the disc that must be inside the image
    DARK_SHARE = (0.05, 0.55) # black panels cover this share of the visible ball
    SPECK = 0.015             # dark blobs smaller than this share are ignored
    BIG_PANEL = 0.25          # a dark blob bigger than this is hair / a shirt, not a panel
    MIN_SOLIDITY = 0.85       # panels are convex; hair, hands, shelves are ragged
    MIN_PANELS = 2            # ...or one clean pentagon (ball seen close up):
    CLEAN_PANEL = dict(share=0.05, solidity=0.92, corners=(4, 7))
    MAX_ORANGE = 0.25         # a disc this orange is the ping pong ball
    RADIUS_TRIES = (0.9, 1.0, 1.12)    # proposal radii are often a little off
    SOURCE_BONUS = {"outline": 0.10, "body": 0.05, "panels": 0.05, "cluster": 0.0}

    def __init__(self, settings):
        self.S = settings
        self.rejected = []

    def detect(self, gray, hsv, orange):
        self.max_r = int(self.MAX_RADIUS * min(gray.shape))
        self.rejected = []
        cands = self._outline_proposals(gray) + self._body_proposals(hsv)
        balls = self._check_all(cands, gray, hsv, orange)
        if not balls:                             # fallback, only when needed
            balls = self._check_all(self._panel_proposals(gray, hsv), gray, hsv, orange)
        return balls

    # ---- proposals ----------------------------------------------------------
    def _outline_proposals(self, gray):
        h, w = gray.shape
        found = cv2.HoughCircles(cv2.GaussianBlur(gray, (7, 7), 1.5), cv2.HOUGH_GRADIENT_ALT,
                                 dp=1.5, minDist=max(15, min(h, w) // 10), param1=250,
                                 param2=self.S.hough_quality,
                                 minRadius=self.MIN_RADIUS, maxRadius=self.max_r)
        return [] if found is None else [(x, y, r, "outline") for x, y, r in found[0][:20]]

    def _body_proposals(self, hsv):
        """Round blobs of neutral (white, grey, black) pixels: the ball body as a whole."""
        k = ellipse_kernel(5)
        body = cv2.inRange(hsv, (0, 0, 40), (179, 2 * self.S.white_sat, 255))
        body = cv2.morphologyEx(body, cv2.MORPH_OPEN, k, iterations=2)
        body = cv2.morphologyEx(body, cv2.MORPH_CLOSE, k, iterations=3)
        out = []
        for c in cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            (x, y), r = cv2.minEnclosingCircle(c)
            if area >= np.pi * self.MIN_RADIUS ** 2 and r <= self.max_r \
                    and area / (np.pi * r * r) > 0.55:
                out.append((x, y, r, "body"))
        return out

    def _panel_proposals(self, gray, hsv, max_groups=6):
        min_r, max_r = self.MIN_RADIUS, self.max_r
        h, w = gray.shape
        dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                     21, max(self.S.min_contrast // 2, 10))
        n, labels, stats, centres = cv2.connectedComponentsWithStats(dark)
        blobs = []                                        # (x, y, size)
        for i in range(1, n):
            bx, by, bw, bh, area = stats[i]
            if not 5 <= area <= (0.6 * max_r) ** 2 or not 0.4 <= bw / bh <= 2.5:
                continue
            if not 0.4 <= area / (bw * bh) <= 0.92:      # a pentagon fills ~0.7 of its box
                continue
            m = max(bw, bh) // 2 + 2
            around = (slice(max(by - m, 0), by + bh + m), slice(max(bx - m, 0), bx + bw + m))
            if np.median(hsv[around][..., 1][labels[around] != i]) > self.S.white_sat:
                continue                                  # sits on skin or colour
            blobs.append((centres[i][0], centres[i][1], np.sqrt(area)))

        groups = sorted(self._group(blobs), key=lambda g: (min(len(g), 4), max(b[2] for b in g)),
                        reverse=True)
        out = []
        for g in groups[:max_groups]:
            gx, gy = np.mean([b[0] for b in g]), np.mean([b[1] for b in g])
            r0 = 2.0 * max(b[2] for b in g)               # front panel sqrt(area) ~ 0.5 R
            if not min_r <= r0 <= max_r:
                continue
            out.append((gx, gy, r0, "cluster"))           # rough guess, always offered
            m = int(2.2 * r0)
            x0, y0 = max(int(gx) - m, 0), max(int(gy) - m, 0)
            roi = cv2.GaussianBlur(gray[y0:min(int(gy) + m, h), x0:min(int(gx) + m, w)], (5, 5), 1.2)
            if min(roi.shape) < 16:
                continue
            found = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1, minDist=r0, param1=60,
                                     param2=max(8, int(0.35 * r0)),
                                     minRadius=max(min_r, int(0.6 * r0)), maxRadius=int(1.7 * r0))
            for cx, cy, cr in ([] if found is None else found[0][:4]):
                if np.hypot(cx + x0 - gx, cy + y0 - gy) < cr:   # must contain the panels
                    out.append((cx + x0, cy + y0, cr, "panels"))
        return out

    @staticmethod
    def _group(blobs):
        """Union-find: blobs within ~3 sizes of each other and of similar size."""
        parent = list(range(len(blobs)))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, (xi, yi, si) in enumerate(blobs):
            for j in range(i + 1, len(blobs)):
                xj, yj, sj = blobs[j]
                if max(si, sj) < 2.5 * min(si, sj) and np.hypot(xi - xj, yi - yj) < 1.6 * (si + sj):
                    parent[root(i)] = root(j)
        groups = {}
        for i, b in enumerate(blobs):
            groups.setdefault(root(i), []).append(b)
        return [g for g in groups.values() if len(g) <= 7]

    # ---- verification -------------------------------------------------------
    def _check_all(self, cands, gray, hsv, orange):
        balls = []
        for x, y, r, source in cands:
            result = self._check(x, y, r, source, gray, hsv, orange)
            if isinstance(result, Ball):
                balls.append(result)
            else:
                self.rejected.append(result)
        # several proposals on one ball: prefer the most precise source
        return keep_best(balls, rank=lambda b: b.score + self.SOURCE_BONUS[b.source])[:3]

    def _check(self, x, y, r, source, gray, hsv, orange):
        """One proposal -> a Ball, or (x, y, r, reason)."""
        if (orange[disc_mask(gray.shape, x, y, r) > 0] > 0).mean() > self.MAX_ORANGE:
            return x, y, r, "orange"
        best, reason = None, None
        for k in self.RADIUS_TRIES:
            score = self.verify(x, y, r * k, gray, hsv)
            if isinstance(score, str):
                reason = reason or score
            elif best is None or score + 0.1 * k > best[0] + 0.1 * best[1]:
                best = (score, k)       # a smaller disc always looks 'cleaner': favour size
        if best is None:
            return x, y, r, reason
        # snap to the ball's real edge, then check the snapped circle again
        x, y, r, edge = outline_support(gray, x, y, r * best[1])
        if edge < self.S.min_edge:
            return x, y, r, f"outline {edge:.2f}"
        score = self.verify(x, y, r, gray, hsv)
        if isinstance(score, str):
            return x, y, r, score
        return Ball("soccer", x, y, r, score, source)

    def measure(self, x, y, r, gray, hsv):
        """Otsu light/dark split of the disc and its statistics, or a reason string."""
        h, w = gray.shape
        ri = int(self.INNER * r)
        if ri < 6:
            return "too small"
        x0, y0 = max(int(x) - ri, 0), max(int(y) - ri, 0)
        x1, y1 = min(int(x) + ri + 1, w), min(int(y) + ri + 1, h)
        inside = disc_mask((y1 - y0, x1 - x0), x - x0, y - y0, ri) > 0
        n = int(inside.sum())
        if n < 100 or n < self.MIN_IN_FRAME * np.pi * ri * ri:
            return "off frame"
        g = gray[y0:y1, x0:x1]
        t, _ = cv2.threshold(g[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark, light = inside & (g <= t), inside & (g > t)
        if not dark.any() or not light.any():
            return "flat"
        panels = []                                       # (share, solidity, corners)
        dark_u8 = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN, ellipse_kernel(3))
        for c in cv2.findContours(dark_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            share = cv2.contourArea(c) / n
            if share >= self.SPECK:
                hull = cv2.contourArea(cv2.convexHull(c))
                corners = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
                panels.append((share, cv2.contourArea(c) / hull if hull else 0.0, corners))
        return {"contrast": float(g[light].mean() - g[dark].mean()),
                "dark": dark.sum() / n,
                "white_sat": float(np.median(hsv[y0:y1, x0:x1, 1][light])),
                "panels": panels}

    def verify(self, x, y, r, gray, hsv):
        """Score 0..1 if the disc looks like the soccer ball, else a short reason string."""
        m = self.measure(x, y, r, gray, hsv)
        if isinstance(m, str):
            return m
        if m["contrast"] < self.S.min_contrast:
            return f"contrast {m['contrast']:.0f}"
        if m["white_sat"] > self.S.white_sat:
            return f"white sat {m['white_sat']:.0f}"
        if not self.DARK_SHARE[0] <= m["dark"] <= self.DARK_SHARE[1]:
            return f"dark {m['dark']:.2f}"

        good, clean = 0, False
        cp = self.CLEAN_PANEL
        for share, solidity, corners in m["panels"]:
            ragged = solidity < self.MIN_SOLIDITY
            if share > self.BIG_PANEL or (ragged and share >= cp["share"]):
                return f"panel {share:.2f}/{solidity:.2f}"     # hair, shirt, shelf shadow
            if ragged:
                continue                                       # small seam junction: ignore
            good += 1
            clean |= (share >= cp["share"] and solidity >= cp["solidity"]
                      and cp["corners"][0] <= corners <= cp["corners"][1])
        if good < self.MIN_PANELS and not clean:
            return f"panels {good}"

        balance = 1 - min(abs(m["dark"] - 0.25) / 0.35, 1)
        return (0.35 * min(m["contrast"] / 100, 1) + 0.25 * balance
                + 0.25 * min(good / 4, 1) + 0.15 * (1 - m["white_sat"] / 255))

    def calibrate(self, gray, hsv, x, y):
        """Find the ball's outline around the click, then set thresholds from its pixels."""
        best = None
        for r in np.geomspace(8, self.MAX_RADIUS * min(gray.shape), 14):
            bx, by, br, edge = outline_support(gray, x, y, r, lo=0.85, hi=1.2)
            if np.hypot(bx - x, by - y) < 0.6 * br and (best is None or edge > best[3]):
                best = (bx, by, br, edge)
        m = self.measure(*best[:3], gray, hsv) if best else "no outline"
        if isinstance(m, str) or best[3] < 0.3:
            print("Soccer calibration: no round ball outline found at the click - "
                  "hold the ball still, fully in view, and click its centre.")
            return
        # generous margins: the ball must still pass when it moves, blurs or turns
        S = self.S
        S.min_contrast = int(np.clip(0.5 * m["contrast"], 30, 90))
        S.white_sat = int(np.clip(m["white_sat"] + 30, 40, 120))
        S.min_edge = float(np.clip(0.5 * best[3], 0.25, 0.45))
        print(f"Soccer calibrated: contrast {m['contrast']:.0f} -> min {S.min_contrast}, "
              f"white sat {m['white_sat']:.0f} -> max {S.white_sat}, "
              f"outline {best[3]:.2f} -> min {S.min_edge:.2f}   (press w to save)")


# =========================================================================== #
#  Object 3: pink sticky note  (colour segmentation + rectangle shape checks)
# =========================================================================== #
class StickyNoteDetector:
    """
    Pink mask -> blobs -> the smallest rotated rectangle around each blob (minAreaRect).
    A sticky note fills its rectangle almost completely, has near-equal sides (a tilt
    toward the camera stretches one side a little), is convex and has about 4 corners.
    A pink ball would fail the fill (a circle fills only pi/4 = 0.79 of its square) and
    the corner count; pink clothing fails fill and convexity.
    """
    MIN_SIDE = 10             # px; smaller blobs are noise
    MAX_ASPECT = 1.8          # longest / shortest side (allows a fair tilt)
    MIN_SOLIDITY = 0.90       # blob area / convex hull area
    CORNERS = (4, 6)          # polygon corners after simplification (a corner may be bent)
    PALE_SAT_MIN = 25         # brightly lit pink: saturation drops to ~60-80 ...
    PALE_VAL_MIN = 200        # ... on very bright pixels
    PALE_HUE_EXTRA = 12       # ... and the hue drifts down by up to this much

    def __init__(self, settings):
        self.S = settings
        self.mask = None
        self.rejected = []

    @staticmethod
    def _hue_range(hsv, lo, hi, sat_min, val_min):
        if lo <= hi:
            return cv2.inRange(hsv, (lo, sat_min, val_min), (hi, 255, 255))
        # range wraps round the end of the hue circle (reds)
        return cv2.inRange(hsv, (lo, sat_min, val_min), (179, 255, 255)) | \
            cv2.inRange(hsv, (0, sat_min, val_min), (hi, 255, 255))

    def make_mask(self, hsv):
        """
        Pink pixels, plus the washed-out pink of a brightly lit note (very bright, low
        saturation, hue drifting a little lower) - but only where it touches clear pink,
        so a pale wall or a white shirt never counts.
        """
        S = self.S
        strong = self._hue_range(hsv, S.note_hue_lo, S.note_hue_hi, S.note_sat_min, S.note_val_min)
        pale = self._hue_range(hsv, (S.note_hue_lo - self.PALE_HUE_EXTRA) % 180, S.note_hue_hi,
                               self.PALE_SAT_MIN, self.PALE_VAL_MIN)
        m = strong | pale
        n, labels = cv2.connectedComponents(m)
        if n > 1:
            keep = np.unique(labels[strong > 0])
            m = (np.isin(labels, keep[keep > 0]) * 255).astype(np.uint8)
        k = ellipse_kernel(5)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    def detect(self, hsv):
        self.mask = self.make_mask(hsv)
        self.rejected = []
        notes = []
        for c in cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            result = self._check(c)
            if isinstance(result, Ball):
                notes.append(result)
            elif result is not None:
                self.rejected.append(result)
        return sorted(notes, key=lambda n: (n.score, n.r), reverse=True)

    def _check(self, contour):
        """One blob -> a note, (x, y, r, reason) if it is not the note, or None (noise)."""
        area = cv2.contourArea(contour)
        if area < self.MIN_SIDE ** 2:
            return None
        (x, y), (w, h), angle = cv2.minAreaRect(contour)
        r = 0.5 * np.hypot(w, h)                  # circle through the corners (for tracking)
        short, long_ = min(w, h), max(w, h)
        if short < self.MIN_SIDE:
            return x, y, r, "too thin"
        fill = area / (w * h)
        if fill < self.S.note_min_fill:
            return x, y, r, f"fill {fill:.2f}"
        aspect = long_ / short
        if aspect > self.MAX_ASPECT:
            return x, y, r, f"aspect {aspect:.1f}"
        hull = cv2.convexHull(contour)
        solidity = area / max(cv2.contourArea(hull), 1)
        if solidity < self.MIN_SOLIDITY:
            return x, y, r, f"solidity {solidity:.2f}"
        corners = len(cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True))
        if not self.CORNERS[0] <= corners <= self.CORNERS[1]:
            return x, y, r, f"corners {corners}"
        score = 0.4 * fill + 0.3 / aspect + 0.3 * solidity
        return Ball("note", x, y, r, score, box=(w, h, angle))

    def calibrate(self, hsv, x, y):
        """Learn the note's colour from a 15x15 patch around the click."""
        p = hsv[max(int(y) - 7, 0):int(y) + 8, max(int(x) - 7, 0):int(x) + 8].reshape(-1, 3)
        hue = int(np.median(p[:, 0]))
        S = self.S
        S.note_hue_lo, S.note_hue_hi = (hue - 12) % 180, (hue + 12) % 180   # may wrap
        S.note_sat_min = int(np.clip(0.6 * np.percentile(p[:, 1], 10), 30, 200))
        S.note_val_min = int(np.clip(0.5 * np.percentile(p[:, 2], 10), 40, 200))
        print(f"Sticky note calibrated: hue {S.note_hue_lo}-{S.note_hue_hi}, "
              f"sat >= {S.note_sat_min}, val >= {S.note_val_min}   (press w to save)")


# =========================================================================== #
#  Optional YOLO12 fallback (COCO class 32 "sports ball")
# =========================================================================== #
class YoloFallback:
    def __init__(self, weights="yolo12n.pt", conf=0.25):
        from ultralytics import YOLO          # only needed with --yolo
        print(f"Loading {weights} (Ultralytics downloads it on first use) ...")
        self.model, self.conf = YOLO(weights), conf

    def detect(self, bgr, orange):
        """Boxes -> balls, labelled by colour (mostly orange = ping pong, else soccer)."""
        res = self.model.predict(bgr, classes=[32], conf=self.conf, imgsz=640, verbose=False)[0]
        out = {}
        for (x0, y0, x1, y1), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x, y, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0 + y1 - y0) / 4
            label = "pingpong" if (orange[int(y0):int(y1), int(x0):int(x1)] > 0).mean() > 0.3 else "soccer"
            out.setdefault(label, []).append(Ball(label, x, y, r, 0.8 * float(c)))
        return out


# =========================================================================== #
#  Kalman track: constant velocity, real time step
# =========================================================================== #
class KalmanTrack:
    """
    State [x, y, vx, vy] in px and px/s. A track is shown only after CONFIRM_HITS detections
    in a row (a one-frame false detection never flashes) and coasts on its prediction for up
    to MAX_MISSED frames.
    """
    CONFIRM_HITS = 3
    MAX_MISSED = 10

    def __init__(self):
        self.reset()

    def reset(self):
        self.kf = None
        self.r = 0.0
        self.hits = self.missed = 0
        self.confirmed = False
        self.trail = []

    @property
    def xy(self):
        return float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])

    def predict_xy(self, dt):
        s = self.kf.statePost[:, 0]
        return s[0] + s[2] * dt, s[1] + s[3] * dt

    def _start(self, ball, noise_px):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kf.statePost = np.array([[ball.x], [ball.y], [0], [0]], np.float32)
        self.kf.errorCovPost = np.diag([noise_px ** 2] * 2 + [500.0 ** 2] * 2).astype(np.float32)
        self.r = ball.r

    def step(self, ball, dt, noise_px, accel):
        """Returns 'DETECTED', 'PREDICTED', 'TENTATIVE' or 'LOST'."""
        if self.kf is None:
            if ball is None:
                return "LOST"
            self._start(ball, noise_px)
        else:
            F = np.eye(4, dtype=np.float32)
            F[0, 2] = F[1, 3] = dt
            a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2          # white-noise acceleration
            self.kf.transitionMatrix = F
            self.kf.processNoiseCov = (accel ** 2 * np.array(
                [[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])).astype(np.float32)
            self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * noise_px ** 2
            self.kf.predict()                                     # also copies into statePost
            if ball is not None:
                self.kf.correct(np.array([[ball.x], [ball.y]], np.float32))
                # radius changes slowly; a sudden jump (bad fit, occlusion) is trusted less
                self.r += (0.15 if abs(ball.r - self.r) < 0.2 * self.r else 0.05) * (ball.r - self.r)

        if ball is None:
            self.missed, self.hits = self.missed + 1, 0
            if not self.confirmed or self.missed > self.MAX_MISSED:
                self.reset()
                return "LOST"
        else:
            self.missed, self.hits = 0, self.hits + 1
            self.confirmed |= self.hits >= self.CONFIRM_HITS
        if not self.confirmed:
            return "TENTATIVE"
        self.trail = (self.trail + [self.xy])[-30:]
        return "DETECTED" if ball is not None else "PREDICTED"


# =========================================================================== #
#  The tracker: runs the detectors, keeps one Kalman track per object, draws
# =========================================================================== #
class TwoBallTracker:
    """Despite the (kept) name it tracks all three objects; see MODES."""
    TUNE_WIN = "Tuning"

    def __init__(self, mode=("pingpong", "soccer", "note"), yolo=False):
        self.S = Settings.load()
        self.pingpong = PingPongDetector(self.S)
        self.soccer = SoccerDetector(self.S)
        self.note = StickyNoteDetector(self.S)
        self.detectors = {"pingpong": self.pingpong, "soccer": self.soccer, "note": self.note}
        self.yolo = YoloFallback() if yolo else None
        self.tracks = {label: KalmanTrack() for label in NAMES}
        self.boxes = {}       # label -> last (w, h, angle) seen, for drawing the note
        self.mode = tuple(mode)
        self.state = {}       # label -> {"status", and when visible "x", "y", "r", ...}
        self.raw = {}         # label -> the detection used this frame (or None)
        self.debug = self.show_raw = False
        self.scale = 1.0
        self.hsv = self.gray = None

    def set_mode(self, mode):
        self.mode = tuple(mode)
        self.boxes = {}
        for t in self.tracks.values():
            t.reset()

    @property
    def rejected(self):
        return [r for label in self.mode for r in self.detectors[label].rejected]

    # ---- per frame ------------------------------------------------------------
    def process(self, frame, dt=1 / 30):
        h, w = frame.shape[:2]
        self.scale = w / PROC_WIDTH if w > PROC_WIDTH else 1.0
        small = cv2.resize(frame, (round(w / self.scale), round(h / self.scale)),
                           interpolation=cv2.INTER_AREA) if self.scale > 1 else frame
        self.hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        self.gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        found = {}
        pp = self.pingpong.detect(self.hsv)     # always run: soccer needs the orange mask
        if "pingpong" in self.mode:
            found["pingpong"] = pp
        if "soccer" in self.mode:
            found["soccer"] = self.soccer.detect(self.gray, self.hsv, self.pingpong.mask)
        if "note" in self.mode:
            found["note"] = self.note.detect(self.hsv)
        missing = [k for k in self.mode if not found.get(k)]
        if self.yolo is not None and missing:
            for label, balls in self.yolo.detect(small, self.pingpong.mask).items():
                if label in missing:          # (YOLO only knows balls, not notes)
                    found[label] = balls

        self.state, self.raw = {}, {}
        for label in self.mode:
            ball = self._choose(label, found.get(label, []), dt)
            self.raw[label] = ball
            self.state[label] = self._update_track(label, ball, dt)
        return self.state

    def _choose(self, label, balls, dt):
        """The candidate nearest the track's prediction wins; far jumps need a high score."""
        track = self.tracks[label]
        if not balls or track.kf is None:
            return balls[0] if balls else None
        px, py = track.predict_xy(dt)
        gate = max(3.0 * track.r, 40.0)
        near = [b for b in balls if np.hypot(b.x - px, b.y - py) < gate]
        if near:
            return min(near, key=lambda b: np.hypot(b.x - px, b.y - py) / gate - b.score)
        return balls[0] if balls[0].score > 0.8 else None

    def _update_track(self, label, ball, dt):
        track = self.tracks[label]
        status = track.step(ball, dt, max(self.S.kalman_noise_px, 1), max(self.S.kalman_accel, 1) * 100.0)
        if ball is not None and ball.box is not None:
            self.boxes[label] = ball.box
        st = {"status": status}
        if status in ("DETECTED", "PREDICTED"):
            s = self.scale
            x, y = track.xy
            st.update(x=x * s, y=y * s, r=track.r * s, missed=track.missed,
                      trail=[(tx * s, ty * s) for tx, ty in track.trail])
            if label in self.boxes:
                w, h, angle = self.boxes[label]
                st["box"] = (w * s, h * s, angle)
        return st

    # ---- masks: pixels of each tracked object (follow the smoothed position) --------
    def masks(self, frame):
        h, w = frame.shape[:2]
        out = {}
        for label, st in self.state.items():
            if "x" not in st:
                continue
            s = self.scale
            disc = disc_mask(self.gray.shape, st["x"] / s, st["y"] / s, st["r"] / s)
            if label == "note" and "box" in st:
                bw, bh, angle = st["box"]
                area = np.zeros(self.gray.shape, np.uint8)
                corners = cv2.boxPoints(((st["x"] / s, st["y"] / s), (bw / s * 1.05, bh / s * 1.05), angle))
                cv2.fillPoly(area, [corners.astype(np.int32)], 255)
                m = cv2.bitwise_and(area, self.note.mask)
            elif label == "pingpong":
                m = cv2.morphologyEx(cv2.bitwise_and(disc, self.pingpong.mask), cv2.MORPH_CLOSE, ellipse_kernel(5))
            else:   # white/grey or dark pixels; skin and coloured background left out
                sat, val = self.hsv[..., 1], self.hsv[..., 2]
                ball_px = (((sat <= 2 * self.S.white_sat) | (val < 90)) * 255).astype(np.uint8)
                m = cv2.morphologyEx(cv2.bitwise_and(disc, ball_px), cv2.MORPH_CLOSE, ellipse_kernel(5), iterations=2)
            big = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            out[label] = (cv2.GaussianBlur(big, (5, 5), 0) > 127).astype(np.uint8) * 255
        return out

    def combined_mask(self, frame):
        m = np.zeros(frame.shape[:2], np.uint8)
        for part in self.masks(frame).values():
            m |= part
        return m

    # ---- drawing ------------------------------------------------------------------
    def draw(self, frame, fps=None):
        out = frame.copy()
        h, w = out.shape[:2]
        th = max(1, round(w / 640))              # line thickness scales with resolution
        centre = (w // 2, h // 2)
        cv2.drawMarker(out, centre, (255, 255, 255), cv2.MARKER_CROSS, 30 * th, th)

        for label, m in self.masks(frame).items():        # translucent mask tint
            tinted = cv2.addWeighted(out, 0.6, np.full_like(out, COLOURS[label]), 0.4, 0)
            out[m > 0] = tinted[m > 0]
        if self.debug:
            self._draw_rejected(out, th)

        lines = [f"mode: {' + '.join(NAMES[k] for k in self.mode)}"
                 + (f"   FPS {fps:4.1f}" if fps else "") + ("   [debug]" if self.debug else "")]
        for label in self.mode:
            st = self.state.get(label, {})
            if "x" in st:
                self._draw_ball(out, label, st, centre, th)
                lines.append(self._status_line(label, st, centre))
            else:
                lines.append(f"{NAMES[label]}: searching")
        self._draw_panel(out, lines, th)
        return out

    def _draw_ball(self, out, label, st, centre, th):
        """Draw one tracked object (circle for the balls, rotated box for the note)."""
        colour = COLOURS[label]
        x, y, r = int(st["x"]), int(st["y"]), int(st["r"])
        trail = [(int(px), int(py)) for px, py in st["trail"]]
        for i in range(1, len(trail)):                    # fading trail
            a = i / len(trail)
            cv2.line(out, trail[i - 1], trail[i], tuple(int(c * a + 40 * (1 - a)) for c in colour),
                     max(1, int(2 * th * a)), cv2.LINE_AA)
        raw = self.raw.get(label)
        if self.show_raw and raw is not None:
            s = self.scale
            cv2.circle(out, (int(raw.x * s), int(raw.y * s)), int(raw.r * s), (255, 255, 255), th, cv2.LINE_AA)
        if "box" in st:                                   # sticky note: its rectangle
            corners = cv2.boxPoints(((st["x"], st["y"]), st["box"][:2], st["box"][2])).astype(np.int32)
            cv2.polylines(out, [corners], True, (0, 0, 0), 4 * th, cv2.LINE_AA)
            cv2.polylines(out, [corners], True, colour, 2 * th, cv2.LINE_AA)
            r = int(max(st["box"][:2]) / 2)               # label just above the box
        else:
            cv2.circle(out, (x, y), r, (0, 0, 0), 4 * th, cv2.LINE_AA)  # dark outline for contrast
            cv2.circle(out, (x, y), r, colour, 2 * th, cv2.LINE_AA)
        cv2.circle(out, (x, y), 3 * th, colour, -1, cv2.LINE_AA)
        cv2.line(out, centre, (x, y), colour, th, cv2.LINE_AA)
        tag = NAMES[label] + (" (predicted)" if st["missed"] >= 3 else "")
        org = (x - r, max(y - r - 8 * th, 15 * th))
        cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, (0, 0, 0), 3 * th, cv2.LINE_AA)
        cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * th, colour, th, cv2.LINE_AA)

    def _draw_rejected(self, out, th):
        s = self.scale
        for x, y, r, reason in self.rejected[:25]:
            cv2.circle(out, (int(x * s), int(y * s)), int(r * s), (0, 0, 255), th, cv2.LINE_AA)
            cv2.putText(out, reason, (int((x - r) * s), int(y * s)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * th, (0, 0, 255), th, cv2.LINE_AA)

    @staticmethod
    def _status_line(label, st, centre):
        ex, ey = st["x"] - centre[0], st["y"] - centre[1]
        state = "PREDICTED" if st["missed"] >= 3 else "TRACKING"
        return (f"{NAMES[label]}: {state} ({st['x']:.0f},{st['y']:.0f}) r {st['r']:.0f}"
                f"  err {ex:+.0f},{ey:+.0f}px ({ex / centre[0]:+.2f},{ey / centre[1]:+.2f})")

    @staticmethod
    def _draw_panel(out, lines, th):
        h, w = out.shape[:2]
        shade = out.copy()
        cv2.rectangle(shade, (0, 0), (min(w, 660 * th), (22 * len(lines) + 10) * th), (0, 0, 0), -1)
        cv2.addWeighted(shade, 0.55, out, 0.45, 0, out)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (8 * th, (20 + 22 * i) * th), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5 * th, (235, 235, 235), th, cv2.LINE_AA)

    # ---- click calibration ----------------------------------------------------------
    def calibrate(self, fx, fy):
        """A click at full-frame pixel (fx, fy): learn that object's appearance."""
        if self.hsv is None:
            return
        x, y = fx / self.scale, fy / self.scale
        patch = self.hsv[max(int(y) - 4, 0):int(y) + 5, max(int(x) - 4, 0):int(x) + 5].reshape(-1, 3)
        hue, sat = float(np.median(patch[:, 0])), float(np.median(patch[:, 1]))
        if len(self.mode) == 1:
            label = self.mode[0]
        elif hue <= 35 and (sat > 80 or (sat > 40 and float(np.median(patch[:, 2])) > 200)):
            label = "pingpong"                    # orange under the cursor
        elif sat > 35 and hue >= 140:
            label = "note"                        # pink under the cursor
        else:
            label = "soccer"
        if label == "soccer":
            self.soccer.calibrate(self.gray, self.hsv, x, y)
        else:
            self.detectors[label].calibrate(self.hsv, x, y)
        self._sync_sliders()

    # ---- tuning sliders (fractions shown in percent) ----------------------------------
    def _to_slider(self, key):
        v = getattr(self.S, key)
        return int(round(v * 100)) if isinstance(v, float) else v

    def open_tuning(self):
        cv2.namedWindow(self.TUNE_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.TUNE_WIN, 420, 360)
        for key, top in SLIDERS.items():
            cv2.createTrackbar(key, self.TUNE_WIN, self._to_slider(key), top, lambda _v: None)

    def read_tuning(self):
        for key in SLIDERS:
            pos = cv2.getTrackbarPos(key, self.TUNE_WIN)
            if pos >= 0:
                setattr(self.S, key, pos / 100 if isinstance(getattr(self.S, key), float) else pos)

    def _sync_sliders(self):
        try:
            if cv2.getWindowProperty(self.TUNE_WIN, cv2.WND_PROP_VISIBLE) >= 1:
                for key in SLIDERS:
                    cv2.setTrackbarPos(key, self.TUNE_WIN, self._to_slider(key))
        except cv2.error:
            pass                                  # tuning window not open


# =========================================================================== #
#  Running on a camera, video or image
# =========================================================================== #
def fit(img, max_w=960, max_h=720):
    """Shrink an image to fit on screen."""
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def open_source(src):
    """
    Webcam index or file. On Windows Media Foundation is tried first: on the rig camera at
    1280x720 it gives 30 FPS, DirectShow only 10 FPS.
    """
    if not src.isdigit():
        return cv2.VideoCapture(src)
    for api in ([cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]):
        cap = cv2.VideoCapture(int(src), api)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.read()[0]:
            return cap
        cap.release()
    return cv2.VideoCapture(int(src))


def run_image(app, path, save):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Could not read image: {path}")
    for _ in range(KalmanTrack.CONFIRM_HITS):        # a photo = the same frame seen 3 times
        app.process(frame)
    for label, st in app.state.items():
        where = f" x={st['x']:.0f} y={st['y']:.0f} r={st['r']:.0f}" if "x" in st else ""
        print(f"{label:9s} {st['status']:9s}{where}")
    if app.debug:
        s = app.scale
        for x, y, r, reason in app.rejected:
            print(f"  rejected ({x * s:.0f},{y * s:.0f}) r={r * s:.0f}: {reason}")
    annotated, mask = app.draw(frame), app.combined_mask(frame)
    if save:
        cv2.imwrite(f"{save}_annotated.png", annotated)
        cv2.imwrite(f"{save}_mask.png", mask)
        print(f"Saved {save}_annotated.png / _mask.png")
        return
    cv2.imshow("Tracking", fit(annotated))
    cv2.imshow("Mask", fit(mask))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


class Recorder:
    """Key r: start / stop saving the raw camera frames to recordings/."""

    def __init__(self):
        self.writer = None

    def toggle(self, frame, fps):
        if self.writer is None:
            os.makedirs(os.path.join(HERE, "recordings"), exist_ok=True)
            path = os.path.join(HERE, "recordings", f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 15.0),
                                          (frame.shape[1], frame.shape[0]))
            print("Recording", path)
        else:
            self.stop()
            print("Recording stopped")

    def write(self, frame):
        if self.writer is not None:
            self.writer.write(frame)

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def save_snapshot(app, frame, annotated):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for suffix, img in (("raw", frame), ("annotated", annotated), ("mask", app.combined_mask(frame))):
        cv2.imwrite(os.path.join(HERE, f"snap_{stamp}_{suffix}.png"), img)
    print("Saved snapshot", stamp)


def run_stream(app, src):
    cap = open_source(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {src}")
    file_dt = None if src.isdigit() else 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    recorder = Recorder()
    show_masks = tuning = False
    prev, fps = time.perf_counter(), 0.0
    view = {"scale": 1.0}                       # window size / frame size, for mouse clicks
    print(__doc__.split("Usage")[0])

    def on_mouse(event, mx, my, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            app.calibrate(mx / view["scale"], my / view["scale"])

    cv2.namedWindow("Tracking")
    cv2.setMouseCallback("Tracking", on_mouse)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        dt, prev = min(now - prev, 0.2), now
        fps = 0.9 * fps + 0.1 / max(dt, 1e-6)
        if tuning:
            app.read_tuning()

        app.process(frame, file_dt or dt)
        annotated = app.draw(frame, fps)
        shown = fit(annotated)
        view["scale"] = shown.shape[1] / annotated.shape[1]
        cv2.imshow("Tracking", shown)
        if show_masks:
            m = app.combined_mask(frame)
            cv2.imshow("Mask", fit(m, 480, 360))
            cv2.imshow("Segmented", fit(cv2.bitwise_and(frame, frame, mask=m), 480, 360))
        recorder.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in MODES:
            app.set_mode(MODES[key])
        elif key == ord("d"):
            app.debug = not app.debug
        elif key == ord("v"):
            app.show_raw = not app.show_raw
        elif key == ord("m"):
            show_masks = not show_masks
            if not show_masks:
                cv2.destroyWindow("Mask")
                cv2.destroyWindow("Segmented")
        elif key == ord("t"):
            tuning = not tuning
            app.open_tuning() if tuning else cv2.destroyWindow(app.TUNE_WIN)
        elif key == ord("w"):
            app.S.save()
            print("Saved", SETTINGS_FILE)
        elif key == ord("s"):
            save_snapshot(app, frame, annotated)
        elif key == ord("r"):
            recorder.toggle(frame, fps)
    recorder.stop()
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Ping pong ball + soccer ball + sticky note tracker")
    ap.add_argument("--source", default="0", help="webcam index, video file or image")
    ap.add_argument("--mode", type=int, default=4, choices=[1, 2, 3, 4],
                    help="1 ping pong, 2 soccer, 3 sticky note, 4 all (switch live with keys 1-4)")
    ap.add_argument("--yolo", action="store_true", help="YOLO12n COCO 'sports ball' fallback")
    ap.add_argument("--debug", action="store_true", help="show rejected candidates")
    ap.add_argument("--save", help="(images) save <prefix>_annotated.png / _mask.png")
    args = ap.parse_args()

    app = TwoBallTracker(MODES[ord(str(args.mode))], yolo=args.yolo)
    app.debug = args.debug
    if os.path.splitext(args.source)[1].lower() in IMAGE_EXT:
        run_image(app, args.source, args.save)
    else:
        run_stream(app, args.source)


if __name__ == "__main__":
    main()
