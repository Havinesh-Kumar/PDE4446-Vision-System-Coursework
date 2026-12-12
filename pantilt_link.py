"""
pantilt_link.py - the three "rigs" the tracker can drive. All share one interface:

    rig.command(pan, tilt)     set the latest absolute aim point (-1..1, clamped)
    rig.stats()                link statistics for the overlay / log
    rig.close()

SerialRig   the real pan-tilt rig: Arduino running the fixed PanTiltSerial firmware.
            Protocol (PanTiltSerial USAGE.md): 115200 8N1, "<pan> <tilt>\\n", reply is the
            2 bytes "OK" with no newline. The board restarts when the port opens.
MockRig     no hardware and no camera motion: records every command so it can be
            plotted and checked (development tool required by the brief).
VirtualRig  simulated pan-tilt: crops a moving window out of a wide camera frame, with
            servo lag, speed limit and camera latency. Closes the loop without hardware.
"""

import threading
import time
from collections import deque

import cv2
import numpy as np


def clamp(v, lo=-1.0, hi=1.0):
    """Clamp to the firmware range; NaN/inf (should never happen) become 0."""
    if not np.isfinite(v):
        return 0.0
    return max(lo, min(hi, float(v)))


def format_command(pan, tilt):
    """'0.123 -0.456\\n' - plain decimals, 3 places, well under the 32-character limit."""
    return f"{clamp(pan):.3f} {clamp(tilt):.3f}\n".encode("ascii")


# --------------------------------------------------------------------------- #
#  Real rig over serial
# --------------------------------------------------------------------------- #
ARDUINO_VIDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4}   # Arduino, CH340, FTDI, CP210x


def find_port():
    """Pick the Arduino's serial port (USB VID or description); Bluetooth ports are skipped."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in ARDUINO_VIDS or "arduino" in (p.description or "").lower():
            return p.device
    usable = [p for p in ports if "bluetooth" not in (p.description or "").lower()]
    if len(usable) == 1:
        return usable[0].device
    listing = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
    raise SystemExit(f"Could not identify the rig's port. Ports found: {listing}. Use --port.")


class SerialRig:
    """
    A background thread owns the port. Every 1/rate_hz seconds it sends the LATEST
    command (older unsent ones are dropped, so the board is never flooded) and waits up
    to `ack_timeout` for "OK". It keeps sending even when the value is unchanged, because
    the firmware relaxes the servos ~1 s after the last command. On a serial error it
    keeps the program running and retries the connection every 2 s.
    """

    def __init__(self, port="auto", rate_hz=30.0, ack_timeout=0.1, start=(0.0, 0.0)):
        """Open the port in a background thread. rate_hz is capped at 50; start is the first command sent."""
        self.port = find_port() if port in (None, "", "auto") else port
        self.period = 1.0 / max(1.0, min(rate_hz, 50.0))     # firmware: 20-50 Hz is ideal
        self.ack_timeout = ack_timeout
        self._cmd = (clamp(start[0]), clamp(start[1]))   # first command = home, not 0 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ser = None
        self.st = {"mode": f"serial {self.port}", "connected": False, "sent": 0, "ok": 0,
                   "timeouts": 0, "rtt_ms": 0.0, "last_error": "", "reconnects": 0}
        self._open()                                          # fail loudly at start-up
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _open(self):
        """Open the serial port at 115200 baud and wait for the board to restart."""
        import serial
        self._ser = serial.Serial(self.port, 115200, timeout=self.ack_timeout,
                                  write_timeout=0.2)
        time.sleep(2.0)                    # the board restarts when the port opens
        self._ser.reset_input_buffer()     # discard the start-up banner
        self.st["connected"] = True
        self.st["last_error"] = ""

    def command(self, pan, tilt):
        """Set the newest target (clamped to -1..1). The thread sends it at the next tick; older ones are dropped."""
        with self._lock:
            self._cmd = (clamp(pan), clamp(tilt))

    def _run(self):
        """Serial thread: send the latest command at a fixed rate, wait for OK, reconnect after errors."""
        import serial
        next_t = time.perf_counter()
        while not self._stop.is_set():
            if self._ser is None:
                try:
                    self._open()
                    self.st["reconnects"] += 1
                except (serial.SerialException, OSError) as e:
                    self.st["last_error"] = str(e)[:60]
                    self._stop.wait(2.0)
                    continue
            with self._lock:
                pan, tilt = self._cmd
            try:
                t0 = time.perf_counter()
                self._ser.write(format_command(pan, tilt))
                reply = self._ser.read(2)           # exactly 2 bytes, never readline()
                self.st["sent"] += 1
                if reply == b"OK":
                    self.st["ok"] += 1
                    rtt = (time.perf_counter() - t0) * 1000
                    self.st["rtt_ms"] = 0.9 * self.st["rtt_ms"] + 0.1 * rtt if self.st["ok"] > 1 else rtt
                else:
                    self.st["timeouts"] += 1        # carry on: next command goes out anyway
                    self._ser.reset_input_buffer()  # resynchronise on stray bytes
            except (serial.SerialException, OSError) as e:
                self.st.update(connected=False, last_error=str(e)[:60])
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
                continue
            next_t += self.period
            delay = next_t - time.perf_counter()
            if delay > 0:
                self._stop.wait(delay)
            else:
                next_t = time.perf_counter()        # fell behind: don't burst to catch up

    def stats(self):
        """Copy of the link statistics (sent, OK, timeouts, round-trip time, errors)."""
        return dict(self.st)

    def close(self):
        """Stop the thread and close the port."""
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self._ser is not None:
            self._ser.close()


# --------------------------------------------------------------------------- #
#  Mock rig: records and plots commands
# --------------------------------------------------------------------------- #
class MockRig:
    """Rig without hardware: records every (rate-limited) command so it can be plotted and checked."""
    def __init__(self, rate_hz=30.0):
        """Mock rig sending at rate_hz (same rate limit as the real link)."""
        self.period = 1.0 / rate_hz
        self.t0 = time.perf_counter()
        self._last_sent = -1e9
        self.history = []                   # (t, pan, tilt) actually "sent" (rate-limited)
        self.st = {"mode": "mock", "connected": True, "sent": 0, "ok": 0, "timeouts": 0,
                   "rtt_ms": 0.0, "last_error": "", "reconnects": 0}

    def command(self, pan, tilt, t=None):
        """Record a command if the rate limit allows; t is stream time for fast replays."""
        t = (time.perf_counter() - self.t0) if t is None else t
        if t - self._last_sent >= self.period * 0.999:      # same rate limit as the real rig
            self._last_sent = t
            self.history.append((t, clamp(pan), clamp(tilt)))
            self.st["sent"] += 1
            self.st["ok"] += 1

    def stats(self):
        """Copy of the (simulated) link statistics."""
        return dict(self.st)

    def plot(self, path):
        """Save a PNG of every command sent (pan and tilt against time)."""
        if not self.history:
            return None
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        h = np.array(self.history)
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.plot(h[:, 0], h[:, 1], label="pan")
        ax.plot(h[:, 0], h[:, 2], label="tilt")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("command (-1..1)")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title(f"Mock rig: {len(h)} commands")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)
        return path

    def close(self):
        """Nothing to release for the mock rig."""
        pass


# --------------------------------------------------------------------------- #
#  Virtual rig: closed loop without hardware
# --------------------------------------------------------------------------- #
class VirtualRig(MockRig):
    """
    The wide camera frame is the "world". The virtual camera sees a window of
    `view_frac` of it, centred where the simulated servos point. Servo model per axis:
    commands arrive `cmd_delay` late, then position follows them with a first-order lag
    `tau` and a top speed `max_speed` (command units per second). The returned view is
    taken from where the servos were `cam_delay` ago (camera latency).

    Geometry: one command unit moves the view by `k` view-widths (k = 1.42 matches a
    ~60 deg webcam on a 170 deg pan servo), so the virtual camera behaves like the real
    one would, just with a smaller reachable range.
    """

    def __init__(self, rate_hz=30.0, view_frac=0.5, k=(1.42, 1.53), tau=0.08,
                 max_speed=2.5, cmd_delay=0.02, cam_delay=0.05):
        """Virtual rig: k = image shift per command unit, tau / max_speed = servo dynamics, delays in s."""
        super().__init__(rate_hz)
        self.st["mode"] = "virtual"
        self.view_frac, self.k = view_frac, k
        self.tau, self.max_speed = tau, max_speed
        self.cmd_delay, self.cam_delay = cmd_delay, cam_delay
        self.t = 0.0
        self.pos = np.zeros(2)                       # actual servo position (cmd units)
        self.cmd_queue = deque()                     # (t_effective, pan, tilt)
        self.target = np.zeros(2)
        self.pos_hist = deque(maxlen=200)            # (t, pan, tilt) for camera latency
        self.view_rect = (0, 0, 0, 0)

    def command(self, pan, tilt, t=None):
        """Queue a rate-limited command; it reaches the simulated servos after cmd_delay."""
        before = self.st["sent"]
        super().command(pan, tilt, self.t)
        if self.st["sent"] != before:                # rate-limited like the real link
            self.cmd_queue.append((self.t + self.cmd_delay, clamp(pan), clamp(tilt)))

    def reachable(self):
        """Largest |command| that still keeps the view inside the wide frame."""
        return ((0.5 / self.view_frac - 0.5) / abs(self.k[0]),
                (0.5 / self.view_frac - 0.5) / abs(self.k[1]))

    def apply(self, frame, dt):
        """Advance the simulation by dt and return what the virtual camera sees."""
        self.t += dt
        while self.cmd_queue and self.cmd_queue[0][0] <= self.t:
            _, p, q = self.cmd_queue.popleft()
            self.target = np.array([p, q])
        lim = np.array(self.reachable())
        goal = np.clip(self.target, -lim, lim)
        step = (goal - self.pos) * (1 - np.exp(-dt / self.tau))
        step = np.clip(step, -self.max_speed * dt, self.max_speed * dt)
        self.pos = self.pos + step
        self.pos_hist.append((self.t, *self.pos))
        seen = self.pos
        for t, p, q in reversed(self.pos_hist):      # position cam_delay ago
            if t <= self.t - self.cam_delay:
                seen = np.array([p, q])
                break
        H, W = frame.shape[:2]
        vw, vh = int(W * self.view_frac), int(H * self.view_frac)
        cx = W / 2 + seen[0] * self.k[0] * vw        # +pan moves the view right
        cy = H / 2 + seen[1] * self.k[1] * vh        # +tilt moves the view down
        x0 = int(np.clip(round(cx - vw / 2), 0, W - vw))
        y0 = int(np.clip(round(cy - vh / 2), 0, H - vh))
        self.view_rect = (x0, y0, vw, vh)
        return frame[y0:y0 + vh, x0:x0 + vw].copy()

    def minimap(self, frame, width=220):
        """Small picture of the wide frame with the virtual camera's window drawn on it."""
        H, W = frame.shape[:2]
        s = width / W
        m = cv2.resize(frame, (width, int(H * s)), interpolation=cv2.INTER_AREA)
        x0, y0, vw, vh = self.view_rect
        cv2.rectangle(m, (int(x0 * s), int(y0 * s)), (int((x0 + vw) * s), int((y0 + vh) * s)),
                      (0, 255, 255), 1)
        return m
