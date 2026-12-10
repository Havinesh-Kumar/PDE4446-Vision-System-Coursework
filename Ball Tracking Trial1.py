"""
two_ball_tracker.py - standalone detector + tracker with segmentation masks.

  Object 1 = orange ping pong ball      Object 2 = mini soccer ball (black/white panels)

Depends only on OpenCV and NumPy (Ultralytics only if --yolo is used).

Keys while running
  1 = track the ping pong ball    2 = track the soccer ball    3 = track both
  click the ping pong ball in the Tracking window = calibrate its colour for your camera
  t = show/hide the tuning sliders           m = show/hide the mask windows
  o = show/hide the raw orange threshold (what the colour step sees)
  v = show/hide raw detections (white) next to the Kalman-smoothed circle (shows its effect)
  s = save snapshot (raw, annotated, mask, cut-out)   r = start/stop recording
  q / Esc = quit

Usage
  python two_ball_tracker.py                       # webcam 0
  python two_ball_tracker.py --source 1            # another webcam
  python two_ball_tracker.py --source clip.mp4     # recorded video (replay test)
  python two_ball_tracker.py --source photo.jpg --save out   # one image -> out_*.png
  python two_ball_tracker.py --yolo                # add YOLO12 (COCO "sports ball") fallback

Pipeline (per frame)
  capture -> downscale to 640 px wide -> Gaussian blur -> HSV + greyscale
  Ping pong : HSV threshold -> erosion -> dilation x2 -> erosion (noise out, holes in)
              -> contours -> distance transform (largest inscribed circle = robust centre)
              -> circle refined on Canny edges; needs edge support + a non-orange ring
              mask = orange region clipped to the refined circle
  Soccer    : circle proposals (Hough circles on the grey image + round white blobs)
              -> each circle verified: Otsu light/dark split, contrast, white parts are
                 unsaturated, dark parts are convex polygon-shaped panels
              -> centre/radius refined on Canny edges
              mask = refined disc minus skin/coloured pixels, morphology, holes filled
  Both      -> pick the detection nearest each track's prediction
            -> constant-velocity Kalman filter (smooths jitter, bridges missed frames);
               a track is shown only after 3 detections in a row (no one-frame flashes)
            -> mask carried along with the Kalman motion and blended over time (no flicker),
               drawn with sub-pixel anti-aliased circles

Why these methods (and not the others from the module list)
  * HSV + morphology + contours: fastest, most reliable cue for a one-colour ball.
  * The soccer ball is white/black like walls, shirts and hair, so colour alone fails;
    Hough circles give its round outline and the panel test checks its texture.
  * ORB: a small, repetitive, low-texture ball gives few distinctive keypoints.
  * Haar cascades: need thousands of labelled images and only give boxes, no mask.
  * YOLO12 (COCO): one "sports ball" class for both balls and ~40-80 ms/frame on a CPU,
    so it is only an optional fallback here (--yolo), labelled by our colour tests.
  * Teachable Machine: trains a whole-image classifier - no position, no mask.
"""

import argparse
import os
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROC_WIDTH = 640           # detection runs on a copy this wide (speed)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

OBJECTS = {  # label -> (display name, BGR colour)
    "pingpong": ("Object 1: ping pong", (0, 140, 255)),
    "soccer": ("Object 2: soccer", (255, 200, 0)),
}
MODES = {ord("1"): ("pingpong",), ord("2"): ("soccer",), ord("3"): ("pingpong", "soccer")}
MODE_NAMES = {("pingpong",): "1 - ping pong", ("soccer",): "2 - soccer",
              ("pingpong", "soccer"): "3 - both"}

# Tunable parameters (also exposed as sliders, key 't'). OpenCV hue runs 0-179.
PARAMS = {
    # Loose on purpose: webcams give much less saturated colour than phone photos. Fingers
    # that merge with the ball are handled by the inscribed-circle + edge test below.
    # Click the ball in the Tracking window to set these from your own camera.
    "orange_h_lo": 3, "orange_h_hi": 25, "orange_s_lo": 100, "orange_v_lo": 90,
    "min_edge_support": 35,   # x100, share of the circle's outline found on Canny edges
    "max_ring_orange": 40,    # x100, max orange share just outside the circle
    "white_s_max": 80,        # white panels must be less saturated than this
    "min_contrast": 45,       # grey-level gap between white and black panels
    "hough_quality": 70,      # x100, HOUGH_GRADIENT_ALT circle "perfectness"
    # Kalman smoothing: higher meas noise / lower accel = smoother but slower to follow
    "kalman_meas_px": 6,      # expected detection noise (px at 640 wide)
    "kalman_accel": 20,       # x100 px/s^2, how hard the ball is expected to accelerate
}
SLIDER_MAX = {"orange_h_lo": 179, "orange_h_hi": 179, "orange_s_lo": 255, "orange_v_lo": 255,
              "min_edge_support": 100, "max_ring_orange": 100, "white_s_max": 255,
              "min_contrast": 150, "hough_quality": 99, "kalman_meas_px": 30, "kalman_accel": 100}
TUNE_WIN = "Tuning"


def ellipse_kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


K5 = ellipse_kernel(5)


# --------------------------------------------------------------------------- #
#  Small data holder
# --------------------------------------------------------------------------- #
class Ball:
    """One detection at processing resolution: centre, radius, score, optional mask."""

    def __init__(self, label, x, y, r, score, mask=None, source=""):
        self.label, self.x, self.y, self.r = label, float(x), float(y), float(r)
        self.score, self.mask, self.source = float(score), mask, source

    def __repr__(self):
        return f"{self.label}({self.x:.0f},{self.y:.0f},r={self.r:.0f},{self.score:.2f},{self.source})"


def fill_holes(mask):
    """Fill everything inside the outer contours (highlights, panel gaps)."""
    out = np.zeros_like(mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def remove_overlaps(balls):
    """Keep the best-scoring ball where several candidates sit on the same spot."""
    kept = []
    for b in sorted(balls, key=lambda b: b.score, reverse=True):
        if all(np.hypot(b.x - k.x, b.y - k.y) > 0.8 * max(b.r, k.r) for k in kept):
            kept.append(b)
    return kept


# --------------------------------------------------------------------------- #
#  Object 1: ping pong ball - colour segmentation + shape test
# --------------------------------------------------------------------------- #
def orange_mask(hsv, P):
    lo = (P["orange_h_lo"], P["orange_s_lo"], P["orange_v_lo"])
    hi = (P["orange_h_hi"], 255, 255)
    m = cv2.inRange(hsv, lo, hi)
    m = cv2.erode(m, K5, iterations=1)     # opening part 1: delete specks
    m = cv2.dilate(m, K5, iterations=2)    # opening part 2 + closing part 1: regrow, bridge gaps
    m = cv2.erode(m, K5, iterations=1)     # closing part 2: restore the true outline
    return m


def detect_pingpong(hsv, gray, P, min_r=6):
    """
    For each orange region:
      1. Distance transform -> the largest circle that fits inside the region. Its centre
         is the point deepest inside the orange, so a finger or shadow merged onto the side
         of the ball cannot drag it off-centre (unlike the enclosing circle or centroid).
      2. Refine that circle on Canny edges and measure how much of its outline is a real
         edge ("edge support"). A ball's outline is a circle; a square or an orange sleeve
         only touches its inscribed circle at a few points -> low support.
      3. The ring just outside the circle must be mostly NOT orange (background).
    """
    mask = orange_mask(hsv, P)
    balls = []
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < np.pi * min_r ** 2:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        region = np.zeros((bh + 2, bw + 2), np.uint8)
        cv2.drawContours(region, [c], -1, 255, cv2.FILLED, offset=(1 - bx, 1 - by))
        dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        _, r_in, _, (px, py) = cv2.minMaxLoc(dist)
        if r_in < min_r:
            continue
        x, y = px + bx - 1, py + by - 1
        # Edges on the SATURATION channel: an orange ball and a cream wall have almost the
        # same grey level (weak grey edge), but very different saturation (strong edge).
        x, y, r, support = refine_on_edges(hsv[:, :, 1], x, y, r_in * 1.05, lo=0.85, hi=1.3)
        if support < P["min_edge_support"] / 100:
            continue
        ring = np.zeros_like(mask)
        cv2.circle(ring, (int(x), int(y)), int(r * 1.3), 255, -1)
        cv2.circle(ring, (int(x), int(y)), int(r * 1.12), 0, -1)
        ring_orange = float((mask[ring > 0] > 0).mean()) if ring.any() else 1.0
        if ring_orange > P["max_ring_orange"] / 100:
            continue
        obj = np.zeros_like(mask)
        cv2.drawContours(obj, [c], -1, 255, cv2.FILLED)
        disc = np.zeros_like(mask)
        cv2.circle(disc, (int(x), int(y)), int(r * 1.03), 255, -1)
        obj = cv2.bitwise_and(obj, disc)            # mask = orange region inside the ball
        # Fingers over the ball pass the loose colour range but are much darker than the
        # ball itself (measured: thumb V ~118 vs ball V ~205-255). Drop clearly darker pixels.
        v = hsv[:, :, 2]
        if obj.any():
            v_ball = float(np.median(v[obj > 0]))
            obj[v < 0.6 * v_ball] = 0
            obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, K5)
        score = 0.6 * min(support / 0.8, 1) + 0.4 * (1 - ring_orange)
        balls.append(Ball("pingpong", x, y, r, score, obj, "colour"))
    return sorted(balls, key=lambda b: b.score, reverse=True), mask


# --------------------------------------------------------------------------- #
#  Object 2: soccer ball - circle proposals + panel verification
# --------------------------------------------------------------------------- #
def soccer_proposals(gray, hsv, P, min_r=10):
    """Candidate circles from two independent cues: round outlines and round white blobs."""
    h, w = gray.shape
    max_r = int(0.45 * min(h, w))
    cands = []
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=min(h, w) / 10,
                               param1=250, param2=P["hough_quality"] / 100,
                               minRadius=min_r, maxRadius=max_r)
    if circles is not None:
        cands += [(x, y, r, "hough") for x, y, r in circles[0][:20]]

    # White body: bright + unsaturated. A big closing swallows the black panels.
    white = cv2.inRange(hsv, (0, 0, 120), (179, P["white_s_max"], 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, K5)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, ellipse_kernel(15))
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        area = cv2.contourArea(c)
        (x, y), r = cv2.minEnclosingCircle(c)
        if min_r <= r <= max_r and area / (np.pi * r * r) > 0.6:
            cands.append((x, y, r, "white-blob"))
    return cands


def check_soccer_disc(x, y, r, gray, hsv, orange, P):
    """
    Decide whether the disc (x, y, r) looks like a black-and-white football.
    Returns a score in 0..1, or None if it fails any test.
    """
    h, w = gray.shape
    ri = int(0.88 * r)                       # stay inside the rim (no background)
    if ri < 8:
        return None
    x0, y0 = max(int(x) - ri, 0), max(int(y) - ri, 0)
    x1, y1 = min(int(x) + ri + 1, w), min(int(y) + ri + 1, h)
    disc = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(disc, (int(x) - x0, int(y) - y0), ri, 255, -1)
    inside = disc > 0
    n = int(inside.sum())
    if n < 150:
        return None
    if (orange[y0:y1, x0:x1][inside] > 0).mean() > 0.25:       # that's the ping pong ball
        return None

    g = gray[y0:y1, x0:x1]
    sat = hsv[y0:y1, x0:x1, 1]
    # Otsu picks the white/black split from this disc's own pixels -> lighting-independent
    t, _ = cv2.threshold(g[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = inside & (g <= t)
    light = inside & (g > t)
    if not dark.any() or not light.any():
        return None
    contrast = float(g[light].mean() - g[dark].mean())
    dark_share = dark.sum() / n
    white_sat = float(np.median(sat[light]))
    if contrast < P["min_contrast"] or not 0.05 <= dark_share <= 0.55 or white_sat > P["white_s_max"]:
        return None

    # The dark parts must be panels: compact, convex polygons of a sensible size.
    dark_u8 = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN, ellipse_kernel(3))
    cnts, _ = cv2.findContours(dark_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    panels, big_clean_panel = 0, False
    for c in cnts:
        share = cv2.contourArea(c) / n
        if share < 0.015:                    # specks, seam lines
            continue
        hull = cv2.contourArea(cv2.convexHull(c))
        solidity = cv2.contourArea(c) / hull if hull else 0
        if share > 0.25 or solidity < 0.8:   # hair, shirt, hand shadow: big or ragged
            return None
        panels += 1
        corners = len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True))
        if share >= 0.05 and solidity >= 0.92 and 4 <= corners <= 7:
            big_clean_panel = True
    # Far away several panels are visible; close up only the front pentagon is whole
    if panels < 2 and not big_clean_panel:
        return None

    return (0.4 * min(contrast / 120, 1) + 0.3 * min(panels / 4, 1)
            + 0.15 * (1 - abs(dark_share - 0.25) / 0.3) + 0.15 * (1 - white_sat / 255))


def refine_on_edges(gray, x, y, r, lo=0.9, hi=1.35):
    """
    Refine centre and radius on the Canny outline: for a 5x5 grid of nearby centres,
    histogram the distance to every edge pixel; the outline makes a sharp peak. The peak
    height / circumference is the share of the outline found ("edge support").
    Returns (x, y, r, support); below 35 % support the input circle is returned unchanged.
    """
    h, w = gray.shape
    R = int(1.5 * r)
    x0, y0, x1, y1 = max(int(x) - R, 0), max(int(y) - R, 0), min(int(x) + R, w), min(int(y) + R, h)
    edges = cv2.Canny(cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1.2), 40, 120)
    ys, xs = np.nonzero(edges)
    if len(xs) < 30:
        return x, y, r, 0.0
    xs, ys = xs + x0, ys + y0
    lo, hi = lo * r, hi * r
    nbins = max(int(hi - lo), 4)
    best = (0.0, x, y, r)
    step = max(0.05 * r, 1.0)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            cx, cy = x + dx * step, y + dy * step
            d = np.hypot(xs - cx, ys - cy)
            hist, bins = np.histogram(d, bins=nbins, range=(lo, hi))
            hist = np.convolve(hist, [1, 1, 1], "same")
            i = int(hist.argmax())
            rr = 0.5 * (bins[i] + bins[i + 1])
            share = hist[i] / (2 * np.pi * rr)
            if share > best[0]:
                best = (share, cx, cy, rr)
    if best[0] < 0.35:                       # no convincing outline: keep the input circle
        return x, y, r, best[0]
    share, cx, cy, rr = best
    # The grid search above is coarse (steps of 5 % of r), which makes the circle hop
    # between grid points from frame to frame. Finish with a least-squares circle fit to
    # the edge pixels on the found outline: sub-pixel and continuous -> no hopping.
    d = np.hypot(xs - cx, ys - cy)
    on = np.abs(d - rr) < max(2.0, 0.04 * rr)
    if on.sum() >= 20:
        px, py = xs[on].astype(np.float64), ys[on].astype(np.float64)
        A = np.column_stack([2 * px, 2 * py, np.ones_like(px)])
        (fx, fy, c), *_ = np.linalg.lstsq(A, px * px + py * py, rcond=None)
        fr = np.sqrt(max(c + fx * fx + fy * fy, 0.0))
        if np.hypot(fx - cx, fy - cy) < 0.15 * rr and abs(fr - rr) < 0.15 * rr:
            cx, cy, rr = fx, fy, fr
    return cx, cy, rr, share


def soccer_mask(x, y, r, hsv, P):
    disc = np.zeros(hsv.shape[:2], np.uint8)
    cv2.circle(disc, (int(x), int(y)), int(r), 255, -1)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    # Ball pixels: unsaturated (white/grey) or dark (black panels). Skin is neither.
    ball_like = ((s <= P["white_s_max"]) | (v < 90)).astype(np.uint8) * 255
    m = cv2.bitwise_and(disc, ball_like)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, K5)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K5, iterations=2)
    # keep the region connected to the centre, then fill panel/seam gaps inside the disc
    num, labels = cv2.connectedComponents(m)
    core = np.zeros_like(m)
    cv2.circle(core, (int(x), int(y)), max(int(0.5 * r), 2), 255, -1)
    ids = [i for i in np.unique(labels[(core > 0) & (m > 0)]) if i > 0]
    m = (np.isin(labels, ids) * 255).astype(np.uint8)
    return cv2.bitwise_and(fill_holes(m), disc)


def detect_soccer(gray, hsv, orange, P):
    found = []
    for x, y, r, src in soccer_proposals(gray, hsv, P):
        # Proposal radii are often a little off: test three sizes and keep the best
        best = None
        for k in (0.9, 1.0, 1.12):
            s = check_soccer_disc(x, y, r * k, gray, hsv, orange, P)
            if s is not None and (best is None or s > best[0]):
                best = (s, r * k)
        if best is not None:
            found.append(Ball("soccer", x, y, best[1], best[0], source=src))
    found = remove_overlaps(found)
    for b in found[:3]:                       # refine + mask only the top few
        b.x, b.y, b.r, _ = refine_on_edges(gray, b.x, b.y, b.r)
        b.mask = soccer_mask(b.x, b.y, b.r, hsv, P)
    return found[:3]


# --------------------------------------------------------------------------- #
#  Optional YOLO12 fallback (COCO class 32 "sports ball")
# --------------------------------------------------------------------------- #
class YoloFallback:
    def __init__(self, weights="yolo12n.pt", conf=0.25):
        from ultralytics import YOLO          # only needed with --yolo
        print(f"Loading {weights} (Ultralytics downloads it on first use) ...")
        self.model, self.conf = YOLO(weights), conf

    def detect(self, bgr, hsv, orange, P):
        res = self.model.predict(bgr, classes=[32], conf=self.conf, imgsz=640, verbose=False)[0]
        out = {}
        for (bx0, by0, bx1, by1), c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            bx0, by0, bx1, by1 = (int(v) for v in (bx0, by0, bx1, by1))
            if bx1 - bx0 < 8 or by1 - by0 < 8:
                continue
            crop = hsv[by0:by1, bx0:bx1]
            x, y, r = (bx0 + bx1) / 2, (by0 + by1) / 2, (bx1 - bx0 + by1 - by0) / 4
            if (orange[by0:by1, bx0:bx1] > 0).mean() > 0.3:
                label, mask = "pingpong", None
            elif (crop[:, :, 1] < P["white_s_max"]).mean() > 0.5 and 0.05 < (crop[:, :, 2] < 80).mean() < 0.6:
                label, mask = "soccer", soccer_mask(x, y, r, hsv, P)
            else:
                continue
            if label == "pingpong":
                mask = np.zeros(hsv.shape[:2], np.uint8)
                cv2.circle(mask, (int(x), int(y)), int(r), 255, -1)
                mask = cv2.bitwise_and(mask, orange)
            out.setdefault(label, []).append(Ball(label, x, y, r, 0.8 * float(c), mask, "yolo"))
        return out


# --------------------------------------------------------------------------- #
#  Kalman tracker (constant velocity, real time step)
# --------------------------------------------------------------------------- #
class KalmanTrack:
    """
    State [x, y, vx, vy] in pixels and pixels/second; measurement [x, y].
    A new track must be detected CONFIRM_HITS frames in a row before it is shown, so a
    one-frame false detection never flashes on screen.
    """
    CONFIRM_HITS = 3

    def __init__(self, max_missed=10, accel_noise=2000.0, meas_noise=6.0):
        self.max_missed, self.q, self.rm = max_missed, accel_noise, meas_noise
        self.reset()

    def reset(self):
        self.x = None            # state vector (4x1) or None when not tracking
        self.P = None
        self.r = 0.0
        self.missed = 0
        self.hits = 0            # consecutive detections while not yet confirmed
        self.confirmed = False
        self.trail = []

    @property
    def active(self):
        return self.x is not None

    def predict_position(self, dt):
        return (float(self.x[0, 0] + self.x[2, 0] * dt), float(self.x[1, 0] + self.x[3, 0] * dt))

    def step(self, ball, dt):
        """Advance by dt seconds and fuse `ball` (or None).
        Returns 'DETECTED' / 'PREDICTED' / 'TENTATIVE' (not yet confirmed) / 'LOST'."""
        if not self.active:
            if ball is None:
                return "LOST"
            self.x = np.array([[ball.x], [ball.y], [0.0], [0.0]])
            self.P = np.diag([self.rm ** 2, self.rm ** 2, 500.0 ** 2, 500.0 ** 2])
            self.r = ball.r
        else:
            F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
            # Process noise: random acceleration of std q px/s^2, independent in x and y.
            # Per axis: q^2 * [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] (position / velocity).
            a, b, c = dt ** 4 / 4, dt ** 3 / 2, dt ** 2
            Q = self.q ** 2 * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + Q
            if ball is not None:
                H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
                R = np.eye(2) * self.rm ** 2
                z = np.array([[ball.x], [ball.y]])
                S = H @ self.P @ H.T + R
                K = self.P @ H.T @ np.linalg.inv(S)
                self.x = self.x + K @ (z - H @ self.x)
                self.P = (np.eye(4) - K @ H) @ self.P
                # Radius changes slowly (distance to camera): heavy smoothing. A sudden
                # big change (partial occlusion, bad fit) is trusted even less.
                alpha = 0.15 if abs(ball.r - self.r) < 0.2 * self.r else 0.05
                self.r += alpha * (ball.r - self.r)
        if ball is None:
            self.missed += 1
            self.hits = 0
            # an unconfirmed track dies at its first miss; a confirmed one coasts
            if not self.confirmed or self.missed > self.max_missed:
                self.reset()
                return "LOST"
        else:
            self.missed = 0
            self.hits += 1
            if self.hits >= self.CONFIRM_HITS:
                self.confirmed = True
        if not self.confirmed:
            return "TENTATIVE"
        self.trail = (self.trail + [(float(self.x[0, 0]), float(self.x[1, 0]))])[-30:]
        return "PREDICTED" if ball is None else "DETECTED"


# --------------------------------------------------------------------------- #
#  Application
# --------------------------------------------------------------------------- #
class TwoBallTracker:
    def __init__(self, mode=("pingpong", "soccer"), yolo=False):
        self.P = dict(PARAMS)
        self.mode = tuple(mode)
        self.tracks = {lbl: KalmanTrack() for lbl in OBJECTS}
        self.yolo = YoloFallback() if yolo else None
        self.state, self.masks = {}, {}
        self.mask_acc = {}        # label -> (running mask 0..1, centre it is aligned to)
        self.show_raw = False     # 'v': also draw the raw (unfiltered) detections
        self.scale = 1.0

    def set_mode(self, mode):
        self.mode = tuple(mode)
        self.mask_acc = {}
        for t in self.tracks.values():
            t.reset()

    def _choose(self, label, balls, dt):
        """Data association: the candidate nearest to the track's prediction wins."""
        if not balls:
            return None
        tr = self.tracks[label]
        if not tr.active:
            return balls[0]
        px, py = tr.predict_position(dt)
        gate = max(3.0 * tr.r, 40.0)
        near = [b for b in balls if np.hypot(b.x - px, b.y - py) < gate]
        if near:
            return min(near, key=lambda b: np.hypot(b.x - px, b.y - py) / gate - b.score)
        return balls[0] if balls[0].score > 0.8 else None    # far jump only if very sure

    def process(self, frame, dt=1 / 30):
        h, w = frame.shape[:2]
        self.scale = w / PROC_WIDTH if w > PROC_WIDTH else 1.0
        small = (cv2.resize(frame, (int(w / self.scale), int(h / self.scale)), interpolation=cv2.INTER_AREA)
                 if self.scale > 1 else frame)
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        found = {}
        pp, orange = detect_pingpong(hsv, gray, self.P)
        self.last_hsv, self.last_orange = hsv, orange    # for click-calibration / 'o' view
        if "pingpong" in self.mode:
            found["pingpong"] = pp
        if "soccer" in self.mode:
            found["soccer"] = detect_soccer(gray, hsv, orange, self.P)
        missing = [l for l in self.mode if not found.get(l)]
        if self.yolo is not None and missing:
            for lbl, balls in self.yolo.detect(small, hsv, orange, self.P).items():
                if lbl in missing:
                    found[lbl] = balls

        s = self.scale
        self.state, self.masks = {}, {}
        for label in self.mode:
            tr = self.tracks[label]
            tr.rm, tr.q = max(self.P["kalman_meas_px"], 1), max(self.P["kalman_accel"], 1) * 100.0
            ball = self._choose(label, found.get(label, []), dt)
            status = tr.step(ball, dt)
            if status in ("LOST", "TENTATIVE"):
                self.state[label] = {"status": status}
                self.mask_acc.pop(label, None)
                continue
            kx, ky = float(tr.x[0, 0]), float(tr.x[1, 0])
            self.state[label] = {"status": status, "x": kx * s, "y": ky * s, "r": tr.r * s,
                                 "ball": ball, "missed": tr.missed,
                                 "trail": [(px * s, py * s) for px, py in tr.trail]}
            m = self._smooth_mask(label, ball, kx, ky, small.shape[:2])
            if m is not None:
                # upscale with interpolation + blur + threshold -> smooth, non-blocky edges
                big = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                k = 2 * int(2 * s) + 1
                big = cv2.GaussianBlur(big, (k, k), 0)
                self.masks[label] = (big > 0.5).astype(np.uint8) * 255
        return self.state

    def _smooth_mask(self, label, ball, kx, ky, shape):
        """
        Temporal mask smoothing at processing resolution. The running mask (0..1 floats)
        is moved with the Kalman estimate each frame, then blended 50/50 with the new
        detection's mask. On a missed frame the moved mask is shown as it is, so the
        mask never blinks off and its edge doesn't flicker pixel-by-pixel.
        """
        acc = self.mask_acc.get(label)
        if acc is not None:
            m, (ax, ay) = acc
            M = np.float32([[1, 0, kx - ax], [0, 1, ky - ay]])
            m = cv2.warpAffine(m, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)
        else:
            m = None
        if ball is not None and ball.mask is not None and ball.mask.any():
            new = ball.mask.astype(np.float32) / 255.0
            m = new if m is None else 0.5 * m + 0.5 * new
        if m is None:
            return None
        self.mask_acc[label] = (m, (kx, ky))
        return m

    # ---- drawing ------------------------------------------------------------
    def draw(self, frame, fps=None):
        out = frame.copy()
        h, w = out.shape[:2]
        th = max(1, int(round(w / 640)))
        fs, s = 0.5 * th, self.scale
        cx, cy = w // 2, h // 2
        cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 30 * th, th)

        SH = 4                     # draw with 1/16-pixel precision: motion glides, no 1 px steps
        F = 1 << SH

        def P(px, py):
            return (int(round(px * F)), int(round(py * F)))

        for label, m in self.masks.items():                 # translucent mask overlay
            col = OBJECTS[label][1]
            tint = np.full_like(out, col)
            sel = m > 0
            out[sel] = cv2.addWeighted(out, 0.6, tint, 0.4, 0)[sel]

        lines = [f"mode {MODE_NAMES[self.mode]}" + (f"   FPS {fps:4.1f}" if fps else "")]
        for label in self.mode:
            name, col = OBJECTS[label]
            st = self.state.get(label, {"status": "LOST"})
            if st["status"] in ("LOST", "TENTATIVE"):
                lines.append(f"{name}: searching")
                continue
            x, y, r, ball = st["x"], st["y"], st["r"], st["ball"]
            coasting = st["missed"] >= 3          # short gaps are drawn exactly like detections
            pts = st["trail"]
            if len(pts) > 1:                      # fading trail
                for i in range(1, len(pts)):
                    a = i / len(pts)
                    c = tuple(int(v * a + 40 * (1 - a)) for v in col)
                    cv2.line(out, P(*pts[i - 1]), P(*pts[i]), c, max(1, int(2 * th * a)), cv2.LINE_AA, SH)
            if self.show_raw and ball is not None:          # raw detection, for comparison
                cv2.circle(out, P(ball.x * s, ball.y * s), int(ball.r * s * F), (255, 255, 255), th, cv2.LINE_AA, SH)
            cv2.circle(out, P(x, y), int(r * F), (0, 0, 0), 4 * th, cv2.LINE_AA, SH)    # dark halo
            cv2.circle(out, P(x, y), int(r * F), col, 2 * th, cv2.LINE_AA, SH)
            cv2.circle(out, P(x, y), int(3 * th * F), col, -1, cv2.LINE_AA, SH)
            cv2.line(out, P(cx, cy), P(x, y), col, th, cv2.LINE_AA, SH)
            tag = name.split(": ")[1] + (" (predicted)" if coasting else "")
            (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
            org = (int(x - tw / 2), max(int(y - r) - 10 * th, tht + 4))
            cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3 * th, cv2.LINE_AA)
            cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
            ex, ey = x - cx, y - cy
            status = "PREDICTED" if coasting else "TRACKING"
            lines.append(f"{name}: {status}  ({x:4.0f},{y:4.0f}) r {r:3.0f}  "
                         f"err {ex:+5.0f},{ey:+5.0f} px = {ex / (w / 2):+.2f},{ey / (h / 2):+.2f}")

        ov = out.copy()
        cv2.rectangle(ov, (0, 0), (min(w, 640 * th), (22 * len(lines) + 10) * th), (0, 0, 0), -1)
        cv2.addWeighted(ov, 0.55, out, 0.45, 0, out)
        for i, t in enumerate(lines):
            cv2.putText(out, t, (8 * th, (20 + 22 * i) * th), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (235, 235, 235), th, cv2.LINE_AA)
        return out

    def mask_views(self, frame):
        combined = np.zeros(frame.shape[:2], np.uint8)
        for m in self.masks.values():
            combined |= m
        return combined, cv2.bitwise_and(frame, frame, mask=combined)

    # ---- click-to-calibrate the orange range ----------------------------------
    def calibrate_orange(self, fx, fy):
        """Set the orange HSV range from a 15x15 patch around full-frame pixel (fx, fy)."""
        hsv = getattr(self, "last_hsv", None)
        if hsv is None:
            return
        x, y = int(fx / self.scale), int(fy / self.scale)
        h, w = hsv.shape[:2]
        patch = hsv[max(y - 7, 0):min(y + 8, h), max(x - 7, 0):min(x + 8, w)].reshape(-1, 3)
        if len(patch) == 0:
            return
        hue = float(np.median(patch[:, 0]))
        s10, v10 = np.percentile(patch[:, 1], 10), np.percentile(patch[:, 2], 10)
        # hue +-9 around the click; S/V floors well below the patch so shading still counts
        self.P.update({"orange_h_lo": int(max(hue - 9, 0)), "orange_h_hi": int(min(hue + 9, 179)),
                       "orange_s_lo": int(np.clip(s10 * 0.6, 50, 200)),
                       "orange_v_lo": int(np.clip(v10 * 0.5, 40, 200))})
        print(f"Clicked HSV ({hue:.0f}, {np.median(patch[:, 1]):.0f}, {np.median(patch[:, 2]):.0f})"
              " -> " + ", ".join(f"{k}={v}" for k, v in self.P.items() if k.startswith("orange")))
        try:
            if cv2.getWindowProperty(TUNE_WIN, cv2.WND_PROP_VISIBLE) >= 1:
                for k in ("orange_h_lo", "orange_h_hi", "orange_s_lo", "orange_v_lo"):
                    cv2.setTrackbarPos(k, TUNE_WIN, self.P[k])
        except cv2.error:
            pass

    # ---- tuning sliders -----------------------------------------------------
    def open_tuning(self):
        cv2.namedWindow(TUNE_WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TUNE_WIN, 420, 330)
        for k, v in self.P.items():
            cv2.createTrackbar(k, TUNE_WIN, v, SLIDER_MAX[k], lambda _v: None)

    def read_tuning(self):
        for k in self.P:
            v = cv2.getTrackbarPos(k, TUNE_WIN)
            if v >= 0:
                self.P[k] = max(v, 1) if k == "hough_quality" else v


def fit(img, max_w=960, max_h=720):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def open_source(src):
    """
    Webcam index or video/image path. On Windows the Media Foundation backend is tried
    first: measured on the rig camera at 1280x720 it delivers 30 FPS, while DirectShow
    only gets the uncompressed YUY2 mode at 10 FPS. DirectShow is the fallback.
    """
    if not src.isdigit():
        return cv2.VideoCapture(src)
    apis = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
    for api in apis:
        cap = cv2.VideoCapture(int(src), api)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # newest frame, less latency
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
    return cv2.VideoCapture(int(src))


def run_image(app, path, save):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Could not read image: {path}")
    for _ in range(KalmanTrack.CONFIRM_HITS):   # a still photo = the same frame seen 3 times
        app.process(frame)
    ann = app.draw(frame)
    mask, cutout = app.mask_views(frame)
    for label, st in app.state.items():
        extra = (f" x={st['x']:.0f} y={st['y']:.0f} r={st['r']:.0f} "
                 f"mask_px={int((app.masks.get(label, np.zeros(1)) > 0).sum())}"
                 if st["status"] != "LOST" else "")
        print(f"{label:9s} {st['status']:9s}{extra}")
    if save:
        for suffix, img in (("annotated", ann), ("mask", mask), ("cutout", cutout)):
            cv2.imwrite(f"{save}_{suffix}.png", img)
        print(f"Saved {save}_annotated.png / _mask.png / _cutout.png")
        return
    cv2.imshow("Tracking", fit(ann))
    cv2.imshow("Mask", fit(mask))
    cv2.imshow("Segmented", fit(cutout))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_stream(app, src):
    cap = open_source(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {src}")
    is_file = not src.isdigit()
    file_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    show_masks, tuning, show_orange, writer = True, False, False, None
    prev, fps = time.perf_counter(), 0.0
    print(__doc__.split("Usage")[0])
    view = {"scale": 1.0}      # display scale of the Tracking window, to map mouse clicks

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            app.calibrate_orange(mx / view["scale"], my / view["scale"])

    cv2.namedWindow("Tracking")
    cv2.setMouseCallback("Tracking", on_mouse)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.perf_counter()
        real_dt, prev = now - prev, now
        fps = 0.9 * fps + 0.1 / max(real_dt, 1e-6)
        if tuning:
            app.read_tuning()
        app.process(frame, file_dt if is_file else min(real_dt, 0.2))
        ann = app.draw(frame, fps)
        shown = fit(ann)
        view["scale"] = shown.shape[1] / ann.shape[1]
        cv2.imshow("Tracking", shown)
        if show_orange:
            cv2.imshow("Orange threshold", fit(app.last_orange, 480, 360))
        if show_masks:
            mask, cutout = app.mask_views(frame)
            cv2.imshow("Mask", fit(mask, 480, 360))
            cv2.imshow("Segmented", fit(cutout, 480, 360))
        if writer is not None:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in MODES:
            app.set_mode(MODES[key])
            print("Mode", MODE_NAMES[app.mode])
        elif key == ord("m"):
            show_masks = not show_masks
            if not show_masks:
                cv2.destroyWindow("Mask")
                cv2.destroyWindow("Segmented")
        elif key == ord("v"):
            app.show_raw = not app.show_raw
            print("Raw detections", "shown (white)" if app.show_raw else "hidden")
        elif key == ord("o"):
            show_orange = not show_orange
            if not show_orange:
                cv2.destroyWindow("Orange threshold")
        elif key == ord("t"):
            tuning = not tuning
            if tuning:
                app.open_tuning()
            else:
                cv2.destroyWindow(TUNE_WIN)
                print("Tuned values:", app.P)
        elif key == ord("s"):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            mask, cutout = app.mask_views(frame)
            for suffix, img in (("raw", frame), ("annotated", ann), ("mask", mask), ("cutout", cutout)):
                cv2.imwrite(os.path.join(HERE, f"snap_{stamp}_{suffix}.png"), img)
            print("Saved snapshot", stamp)
        elif key == ord("r"):
            if writer is None:
                os.makedirs(os.path.join(HERE, "recordings"), exist_ok=True)
                path = os.path.join(HERE, "recordings", f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                fh, fw = frame.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 15.0), (fw, fh))
                print("Recording", path)
            else:
                writer.release()
                writer = None
                print("Recording stopped")
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Ping pong + soccer ball tracker with masks")
    ap.add_argument("--source", default="0", help="webcam index, video file or image")
    ap.add_argument("--mode", type=int, default=3, choices=[1, 2, 3],
                    help="1 ping pong, 2 soccer, 3 both (switch live with keys 1/2/3)")
    ap.add_argument("--yolo", action="store_true", help="YOLO12n COCO 'sports ball' fallback")
    ap.add_argument("--save", help="(images) save <prefix>_annotated/_mask/_cutout.png")
    args = ap.parse_args()

    app = TwoBallTracker(MODES[ord(str(args.mode))], yolo=args.yolo)
    if os.path.splitext(args.source)[1].lower() in IMAGE_EXT:
        run_image(app, args.source, args.save)
    else:
        run_stream(app, args.source)


if __name__ == "__main__":
    main()
