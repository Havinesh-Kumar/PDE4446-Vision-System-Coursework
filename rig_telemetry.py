"""
rig_telemetry.py - logging and live charts for the pan-tilt tracker.

RunLogger   one CSV row per frame (rig_logs/<tag>_<time>.csv) and, at the end, a JSON
            summary with the numbers the README needs: centring error, FPS, detection
            rate, link quality. Also saves a PNG plot of error and commands over time.
StripChart  small live chart of pan/tilt commands and centring error for the overlay.

  python rig_telemetry.py rig_logs/run_xxx.csv     re-plot / re-summarise an old log
"""

import csv
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "rig_logs")

FIELDS = ["t", "dt", "fps", "mode", "status", "meas_x", "meas_y", "err_x_px", "err_y_px",
          "err_norm", "pan", "tilt", "kalman", "tracking", "link_sent", "link_ok", "link_timeouts"]


class RunLogger:
    """Writes one CSV row per frame, then a summary JSON and a plot when the run ends."""
    def __init__(self, tag="run", meta=None):
        """Create rig_logs/<tag>_<time>.csv; meta is copied into the summary."""
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.base = os.path.join(LOG_DIR, f"{tag}_{stamp}")
        self.csv_path = self.base + ".csv"
        self.meta = meta or {}
        self._f = open(self.csv_path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        self.t = 0.0

    def log(self, **row):
        """Append one frame's values (missing fields are left empty); t is accumulated from dt."""
        self.t += row.get("dt", 0.0)
        row["t"] = round(self.t, 4)
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 4)
        self._w.writerow({k: row.get(k, "") for k in FIELDS})

    def close(self, link_stats=None):
        """Close the CSV and write the summary JSON and plot; returns the summary."""
        self._f.close()
        summary = summarise(self.csv_path, self.meta, link_stats)
        with open(self.base + "_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        try:
            plot_log(self.csv_path, self.base + "_plot.png")
            summary["plot"] = self.base + "_plot.png"
        except Exception as e:                       # plotting must never lose the log
            summary["plot"] = f"failed: {e}"
        return summary


def _load(csv_path):
    """Read a run CSV; returns the rows and a helper that gives one column as a float array."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    def col(name):
        """One CSV column as floats (empty cells become NaN)."""
        return np.array([float(r[name]) if r[name] not in ("", "None") else np.nan for r in rows])
    return rows, col


def smoothness(t, pan, tilt):
    """
    How smoothly the rig was driven, from the command history:
      cmd_speed_rms   average command speed (units/s)
      cmd_accel_rms   how hard the speed changes (units/s^2): low = gentle ramps
      cmd_jerk_rms    how abruptly the acceleration changes (units/s^3): low = no jolts
      reversals_per_s direction changes per second while moving (hunting / jitter)
    """
    if len(t) < 5:
        return {}
    dt = np.clip(np.diff(t), 1e-3, None)
    v = np.stack([np.diff(pan), np.diff(tilt)], 1) / dt[:, None]
    acc = np.diff(v, axis=0) / dt[1:, None]
    jerk = np.diff(acc, axis=0) / dt[2:, None]
    rev = 0
    for k in range(2):
        moving = np.abs(v[:, k]) > 0.02                  # ignore the servos resting
        sgn = np.sign(v[moving, k])
        rev += int((sgn[1:] != sgn[:-1]).sum())
    duration = max(float(t[-1] - t[0]), 1e-3)
    return {"cmd_speed_rms": round(float(np.sqrt(np.nanmean((v ** 2).sum(1)))), 4),
            "cmd_accel_rms": round(float(np.sqrt(np.nanmean((acc ** 2).sum(1)))), 3),
            "cmd_jerk_rms": round(float(np.sqrt(np.nanmean((jerk ** 2).sum(1)))), 1),
            "reversals_per_s": round(rev / duration, 2)}


def summarise(csv_path, meta=None, link_stats=None):
    """Compute the run summary: centring error statistics, FPS, detection rate, smoothness, link quality."""
    rows, col = _load(csv_path)
    n = len(rows)
    out = dict(meta or {})
    out["frames"] = n
    if n == 0:
        return out
    t, fps, err = col("t"), col("fps"), col("err_norm")
    ex, ey = col("err_x_px"), col("err_y_px")
    det = ~np.isnan(err)
    out["duration_s"] = round(float(t[-1]), 2)
    f = fps[n // 10:] if n > 20 else fps                 # skip start-up frames
    out["fps_mean"] = round(float(np.nanmean(f)), 1)
    out["fps_min"] = round(float(np.nanmin(f)), 1)
    out["detection_rate_pct"] = round(100 * det.mean(), 1)
    if det.any():
        e = err[det]
        epx = np.hypot(ex[det], ey[det])
        out["centring_error_norm_mean"] = round(float(e.mean()), 4)
        out["centring_error_norm_median"] = round(float(np.median(e)), 4)
        out["centring_error_norm_p95"] = round(float(np.percentile(e, 95)), 4)
        out["centring_error_px_mean"] = round(float(epx.mean()), 1)
        out["centring_error_px_median"] = round(float(np.median(epx)), 1)
        out["centring_error_px_p95"] = round(float(np.percentile(epx, 95)), 1)
        out["within_10pct_of_frame_pct"] = round(100 * float((e < 0.1).mean()), 1)
    pan, tilt = col("pan"), col("tilt")
    out["command_step_mean"] = round(float(np.nanmean(np.hypot(np.diff(pan), np.diff(tilt)))), 5) if n > 1 else 0
    out.update(smoothness(t, pan, tilt))
    if link_stats:
        sent = max(link_stats.get("sent", 0), 1)
        out["link_mode"] = link_stats.get("mode")
        out["link_commands_sent"] = link_stats.get("sent", 0)
        out["link_ok_pct"] = round(100 * link_stats.get("ok", 0) / sent, 1)
        out["link_timeouts"] = link_stats.get("timeouts", 0)
        out["link_rtt_ms"] = round(link_stats.get("rtt_ms", 0.0), 1)
    return out


def plot_log(csv_path, png_path):
    """Save a PNG with the centring error and the pan/tilt commands over time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, col = _load(csv_path)
    t = col("t")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(t, col("err_x_px"), label="error x (px)", lw=1)
    ax[0].plot(t, col("err_y_px"), label="error y (px)", lw=1)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_ylabel("centring error (px)")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, col("pan"), label="pan command", lw=1)
    ax[1].plot(t, col("tilt"), label="tilt command", lw=1)
    ax[1].set_ylim(-1.05, 1.05)
    ax[1].set_ylabel("command")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.3)
    fig.suptitle(os.path.basename(csv_path))
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)


class StripChart:
    """Rolling chart: pan (orange), tilt (cyan), centring error (white, 0..0.5 of frame)."""

    def __init__(self, w=260, h=110, n=150):
        """Rolling buffers of the last n samples for a w x h chart."""
        self.w, self.h = w, h
        self.pan, self.tilt, self.err = (deque(maxlen=n) for _ in range(3))

    def add(self, pan, tilt, err):
        """Add one sample; the error is scaled from 0..0.5 of the frame to the chart's -1..1 range."""
        self.pan.append(pan)
        self.tilt.append(tilt)
        self.err.append(np.nan if err is None else min(err, 0.5) * 4 - 1)  # 0..0.5 -> -1..1

    def render(self):
        """Draw the chart: pan (orange), tilt (blue) and error (white) on a dark background."""
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        cv2.line(img, (0, self.h // 2), (self.w, self.h // 2), (70, 70, 70), 1)
        n = self.pan.maxlen
        for data, col in ((self.err, (220, 220, 220)), (self.pan, (0, 160, 255)),
                          (self.tilt, (255, 200, 0))):
            pts = [(int(i * (self.w - 1) / (n - 1)), int((1 - v) / 2 * (self.h - 1)))
                   for i, v in enumerate(data) if np.isfinite(v)]
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, col, 1, cv2.LINE_AA)
        for i, (txt, col) in enumerate((("pan", (0, 160, 255)), ("tilt", (255, 200, 0)),
                                        ("error", (220, 220, 220)))):
            cv2.putText(img, txt, (4 + 50 * i, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        return img


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python rig_telemetry.py rig_logs/<run>.csv")
    path = sys.argv[1]
    s = summarise(path)
    plot_log(path, path.replace(".csv", "_plot.png"))
    for k, v in s.items():
        print(f"  {k:32s} {v}")
    print("plot:", path.replace(".csv", "_plot.png"))
